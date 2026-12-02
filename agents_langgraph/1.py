from langgraph.graph import StateGraph,START,END
from agents_langgraph.state import AgentState
from rag.query_processor import rewrite_query
from agents.multi_agent_loop import retrieve,review,answer
from memory.preference_store import load_preferences,format_preferences
from config.settings import USER_ID
from rag.retrieve import rerank_evidences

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
    verdict = review(question,evidence)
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
    result = answer(question,evidence,prefs_text,history)
    return {"answer":result}



"""
  ┌────────────────────────────┬──────────────────────────────┐
  │            对象            │             作用              │
  ├────────────────────────────┼──────────────────────────────┤
  │ StateGraph(AgentState)     │ 创建一张使用 AgentState 的图   │
  ├────────────────────────────┼──────────────────────────────┤
  │ add_node(...)              │ 把函数注册成图节点             │
  ├────────────────────────────┼──────────────────────────────┤
  │ add_edge(...)              │ 指定固定执行顺序               │
  ├────────────────────────────┼──────────────────────────────┤
  │ add_conditional_edges(...) │ 根据路由函数选择下一个节点      │
  ├────────────────────────────┼──────────────────────────────┤
  │ compile()                  │ 生成可执行的图                 │
  └────────────────────────────┴──────────────────────────────┘

  StateGraph + TypedDict 定义共享状态
  - add_node：节点只返回自己改动的字段
  - add_edge：固定流向
  - add_conditional_edges：根据路由函数决定分支和循环
  - compile() + invoke()：编译并跑完一张图
"""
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


#编成函数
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
    return result

"""
 你现在用到了 LangGraph 最基础、最核心的那一半：

  - StateGraph + TypedDict 定义共享状态
  - add_node：节点只返回自己改动的字段
  - add_edge：固定流向
  - add_conditional_edges：根据路由函数决定分支和循环
  - compile() + invoke()：编译并跑完一张图

  这确实就是 LangGraph 的“世界观”——把 Agent 流程画成有向图，用 State 在节点间传数据。

  但它还有另一半很重要的能力，你目前一个都还没用到（而这些往往才是大项目选它的原因）：

  ┌──────────────────────────────┬──────────────────────────────┬──────────────────────────────┐
  │         还没学的能力          │           干什么用            │           实际例子          │
  ├──────────────────────────────┼──────────────────────────────┼──────────────────────────────┤
  │ 1. graph.stream() 流式       │ 实时吐出节点进度或 token        │ 前端能看到“正在检索… →      │
  │                              │                              │ 正在审核… → 逐字输出”         │
  ├──────────────────────────────┼──────────────────────────────┼──────────────────────────────┤
  │ 2. Checkpointer 状态持久化   │ 每走完一个节点自动把 State   │ 服务重启/断掉后，可以从第 2    │
  │                              │ 存库                         │ 步继续，不用重头跑             │
  ├──────────────────────────────┼──────────────────────────────┼──────────────────────────────┤
  │ 3. Human-in-the-loop（interr │ 走到关键节点暂停，等人工确认 │ 发邮件/下单前暂停，用户点“确      │
  │ upt）                        │                              │ 认”才继续往下走               │
  ├──────────────────────────────┼──────────────────────────────┼──────────────────────────────┤
  │ 4. Reducer 与并行分支        │ 多条线同时跑，结果自动合并进  │ 同时派两个检索员：一个搜内部   │
  │                              │ 同一个 State 字段             │ 文档、一个搜网页，互不等待     │
  ├──────────────────────────────┼──────────────────────────────┼──────────────────────────────┤
  │ 5. Subgraph（子图）          │ 大图套小图                   │ 像你看到的 clone-agent        │
  │                              │                              │ 那种几十个节点的复杂流水线     e │
  └──────────────────────────────┴──────────────────────────────┴──────────────────────────────┘

  
  ┌──────────────────────────────┬────────────────────────────────┐
  │           调用方式           │              结果              │
  ├──────────────────────────────┼────────────────────────────────┤
  │ graph.invoke()               │ 等整张图完成后返回最终 State   │
  ├──────────────────────────────┼────────────────────────────────┤
  │ print(final["answer"])       │ 一次性打印完整答案             │
  ├──────────────────────────────┼────────────────────────────────┤
  │ graph.stream()               │ 可以观察图中每个节点逐步执行   │
  ├──────────────────────────────┼────────────────────────────────┤
  │ 节点内部使用生成器并逐段传递 │ 才能实现真正的逐字/逐段回答--- │
  └──────────────────────────────┴────────────────────────────────┘
   LangGraph 的 stream_mode 最常用的有两种：

  ┌─────────────┬───────────────────────────┬─────────────────────────────────────────────────┐
  │ stream_mode │    每次 yield 出来什么    │                   适合干什么                    │
  ├─────────────┼───────────────────────────┼─────────────────────────────────────────────────┤
  │ "updates"   │ 刚跑完的节点名 +          │ 给前端显示进度：“正在检索…”“正在审核…”          │
  │             │ 它更新了哪几个字段        │                                                 │
  ├─────────────┼───────────────────────────┼─────────────────────────────────────────────────┤
  │ "messages"  │ 模型生成时的逐个 token    │ 给前端打字机式逐字输出（前提是里面用 LangChain  │
  │             │                           │ 模型调 LLM）                                    │
  └─────────────┴───────────────────────────┴─────────────────────────────────────────────────┘

  先做个小实验，只改运行命令、不改任何代码：把你 langgraph_test.py 里的
  graph.invoke(initial_state) 想象成换成 graph.stream(initial_state,stream_mode="updates")，看看用 for chunk in graph.stream(...): print(chunk) 会吐出什么。

  你可以直接在 agents_langgraph/langgraph_test.py 里把最后几行临时改成遍历graph.stream(initial_state, stream_mode="updates")

  
  所以准确地说：你学完了 LangGraph 的“单线程图编排基础”，还没碰“流式、持久化、人工介入、并行”。
  

  真实做项目时，工程上一般是开头二选一：
  - 流程简单、确定（比如你现在这个：固定顺序 + 最多 2 轮补充，总共百来行）：
    很多团队根本不用 LangGraph，直接手写 Python 函数更轻量、好调试、没有框架封装。
  - 流程复杂（需要并行、断点续跑、人工审批、几十个状态跳转）：
    一开始就会直接用 LangGraph 搭图，不会先手写一套再重写一遍。


一、LangChain 和 LangGraph 的关系（你的理解对不对）
  
  完全对。 用一句话分清它们各自负责哪一层：

  - LangChain 负责单个零件（积木）：
    - 统一调模型（ChatOllama / ChatOpenAI，不用自己手写 requests.post 和解析 content）
    - Prompt 模板（ChatPromptTemplate）
    - 结构化输出（with_structured_output，不用手写 json.loads + try/except）
    - 工具定义（@tool，替代你手写的 Pydantic + TOOLS 字典）
  - LangGraph 负责把零件连成流程图（编排）：
    - 共享 State
    - 节点（Node）
    - 边和条件循环（Edge / Conditional Edge）
    - 图级流式输出、状态持久化、人工介入

  你现在的状态其实是：“手写零件（requests + retrieve/review/answer） + LangGraph 编排”。
  """