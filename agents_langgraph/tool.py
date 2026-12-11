"""
from langchain_core.tools import tool
from tools.search_tool import search_google   #工具1：加入搜索工具
from rag.retrieve import retrieve_one_query   #工具2：加入检索工具
retrieve_company_docs =tool(retrieve_one_query)
search_google_tool = tool(search_google)  #因为原函数不是当场定义的，不能直接 @tool 装饰，要用 tool(...) 转换。还有一个因为原函数没有加description所以我们要加一个
print(type(search_google_tool)) #<class 'langchain_core.tools.structured.StructuredTool'>
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
llm_with_tools = llm.bind_tools([search_google_tool])
response = llm_with_tools.invoke("今天上海天气怎么样？")   #这是大模型对问题的第一次回答
print("content:",response.content)
print("tool_call:",response.tool_calls)
result = search_google_tool.invoke(response.tool_calls[0])   #这就是ToolMessage
print("result:",result)
messages = [{"role":"user","content":"今天上海天气怎么样？"},response,result]
final_result = llm_with_tools.invoke(messages)
print(final_result.content)
#在搜索的时候如遇错误返回的是None，没办法处理，原函数保留 None，LangChain工具层把None转成明确文本，不改原函数，但要写包装 
"""

#加入检索这个工具，并且为google搜索这个工具加上明确文本
from langchain_core.tools import tool
from tools.search_tool import search_google
from rag.retrieve import retrieve_one_query
from langchain_core.messages import ToolMessage
@tool
def retrieve_company_docs(query:str) -> str:
    """检索公司内部控制手册等内部文档。当用户询问公司制度、流程、规定相关问题时使用。"""
    docs = retrieve_one_query(query)
    if not docs:
        return "未检索到相关内部文档"
    return "\n\n".join(docs)
@tool
def search_google_tool(query:str) ->str:
    """
    通用网络搜索。
    当需要实时信息（天气、新闻、股票）、百科常识，或内部文档中没有答案时使用。
    """
    results = search_google(query)
    if results is None:
        return "明确的失败说明"
    return results 
print(type(search_google_tool)) #<class 'langchain_core.tools.structured.StructuredTool'>
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
llm_with_tools = llm.bind_tools([search_google_tool,retrieve_company_docs])
messages =[{"role":"user","content":"公司采购审批流程是怎样的？"}]
dengji_list = {f.name:f for f in [search_google_tool,retrieve_company_docs]}  #定义工具登记表
max_round =3
finished =False
for i in range(max_round):
    response = llm_with_tools.invoke(messages)
    print("response.tool_calls:",response.tool_calls)
    print(f"[第{i+1}轮] tool_calls={len(response.tool_calls)}")
    if not response.tool_calls:
        finished =True
        break
    else:
        messages.append(response)
        for c in response.tool_calls:
            tl=dengji_list.get(c["name"])
            if tl:
                res = tl.invoke(c)
                messages.append(res)
            else:
                messages.append(ToolMessage(content=f"未知工具:{c['name']}"))
print(messages)
if finished:
    print("response.content:",response.content)
else:
    result = llm.invoke(messages)
    print(result.content)

"""
ToolNode是LangGraph提供的现成节点，替掉你这段循环。ToolNode 只负责"执行工具"这一件事，路由和循环仍由图控制。使用toolnode较多的是在图里面
for c in response.tool_calls:
      tl = dengji_list.get(c["name"])       # 查表
      if tl:
          messages.append(tl.invoke(c))     # 执行
      else:
          messages.append(ToolMessage(...)) # 未知工具
接tool_node_graph.py
"""
