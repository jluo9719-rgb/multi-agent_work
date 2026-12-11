from langgraph.graph import StateGraph,START,END
from agents_langgraph.state import AgentState
from rag.query_processor import rewrite_query
from agents.multi_agent_loop import retrieve
from memory.preference_store import load_preferences,format_preferences
from config.settings import USER_ID
from rag.retrieve import rerank_evidences
from agents_langgraph.chain import review_with_langchain_cpt,answer_with_langchain_cpt

#问题改写节点
def rewrite_node(state:AgentState)->dict:   
    question = state["question"]
    history = state["history"]
    if history:
        full_question = rewrite_query(question,history)
    else:
        full_question = question
    return {"full_question":full_question}



#检索节点
def retrieve_node(state:AgentState)->dict:
    question = state["full_question"]
    verdict = state.get("verdict",{})
    evidence = state.get("evidence",[])
    rounds = state.get("rounds",0)
    missing = verdict.get("missing","")
    if not missing or missing =="审核员输出解析失败":
        evidences=retrieve(question)
    else:
        new_evidence =retrieve(question,hint=missing,max_queries=6)
        evidences = evidence+new_evidence
        rounds+=1
    final_evidence = rerank_evidences(question, evidences,store=10)
    print(f"当前rounds的值:{rounds},最终证据条数：{len(final_evidence)}")
    return {"evidence":final_evidence,"rounds":rounds}


#审核节点
def review_node(state:AgentState) -> dict:
    question = state["full_question"]
    evidence = state["evidence"]
    #verdict = review(question,evidence)   使用多agent的review
    verdict = review_with_langchain_cpt(question,evidence)  #使用langchain版本的verdict
    print(f"审核结果：{verdict}")
    return {"verdict":verdict}


#条件边：(路由函数)
def route_after_review(state:AgentState) -> str:
    verdict = state.get("verdict",{})
    missing = verdict.get("missing","")
    next_node =""
    if verdict.get("okay"):
        next_node = "answer"
    elif not missing or missing =="审核员输出解析失败":
        next_node = "answer"
    elif state["rounds"] >= state["max_rounds"]:
        next_node = "answer"
    else:
        next_node = "retrieve"
    print(f"[路由节点] 下一步进入：{next_node}")
    return next_node



#回答节点
def answer_node(state:AgentState)-> dict:
    prefs = load_preferences(USER_ID)
    prefs_text = ("已知用户信息：\n"+format_preferences(prefs)) if prefs else ""
    question = state["full_question"]
    evidence = state["evidence"]
    history = state["history"]
    # result = answer(question,evidence,prefs_text,history)   使用多agent的answer
    result = answer_with_langchain_cpt(question,evidence,prefs_text,history)  #使用langchain版answer
    return {"answer":result}

#创建图
builder = StateGraph(AgentState)   
#创建四个节点
builder.add_node("rewrite",rewrite_node)  
builder.add_node("retrieve",retrieve_node) 
builder.add_node("review",review_node) 
builder.add_node("answer",answer_node) 
#添加执行顺序
builder.add_edge(START,"rewrite")
builder.add_edge("rewrite","retrieve")
builder.add_edge("retrieve","review")
builder.add_edge("answer",END)
#添加条件边调用(审核后的条件循环)
builder.add_conditional_edges("review",route_after_review,{"answer":"answer","retrieve":"retrieve"})  #起点节点名,路由函数对象,路由返回值到节点名的字典


graph = builder.compile()


#整段打印结果
def run_langgraph(question,history=None,max_rounds=2):
    initial_state = {
        "question": question,
        "history": history or [],
        "evidence": [],
        "verdict": {},
        "answer": "",
        "full_question": "",
        "rounds": 0,
        "max_rounds": max_rounds,
    }
    result = graph.invoke(initial_state)  
    """  result的值
     {
      "question": "...",
      "history": [...],
      "evidence": [...],          # 最终证据列表
      "verdict": {...},           # 最后一次审核结果
      "answer": "...",            # ← 你真正要的
      "full_question": "...",
      "rounds": 2,
      "max_rounds": 2,
    }
    """
    return result["answer"]



#逐字打印结果（要改为langchain版本就将接入api的哪儿输出的函数改为这个就好了）
def run_langgraph_stream(question,history=None,max_rounds=2):
    initial_state = {
        "question": question,
        "history": history or [],
        "evidence": [],
        "verdict": {},
        "answer": "",
        "full_question": "",
        "rounds": 0,
        "max_rounds": max_rounds,
    }
    result = graph.stream(initial_state,stream_mode="messages") 
    for chunk in result:
        message,metadata =chunk   #将chunk这个一个大的元组分为message和metadata这两个
        if metadata.get("langgraph_node")=="answer":   #只要answer给出的结果
            text = message.content
            if text:
                yield text
