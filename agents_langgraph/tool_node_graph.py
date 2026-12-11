"""

把tool.py 的整个循环改写成：State + 模型节点 + ToolNode + 条件边

ToolNode是LangGraph提供的现成节点，替掉你这段循环。ToolNode 只负责"执行工具"这一件事，路由和循环仍由图控制。
for c in response.tool_calls:
      tl = dengji_list.get(c["name"])       # 查表
      if tl:
          messages.append(tl.invoke(c))     # 执行
      else:
          messages.append(ToolMessage(...)) # 未知工具
"""
from rich.pretty import pprint as print
from langgraph.graph import StateGraph,START,END
import operator   #python标准库
from langchain_core.messages import AnyMessage   #AnyMessage 是"所有消息类型的联合"，用来标注类型，不是拿来做字段名的，这里的anymessages代表可以是任意一种消息格式，包括(HumanMessage,AiMessage,ToolMessage,SystemMessage)
from typing import TypedDict,Annotated
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3:8b",base_url="http://localhost:11434",)

class State(TypedDict):
    messages: Annotated[list[AnyMessage],operator.add]  

"""
  class state(TypedDict):          # 定义一个"状态字典"的结构
      messages:                          # 字段名叫 messages
          Annotated[                     # 附带额外信息
              list[AnyMessage],          # 类型：消息对象组成的列表，这个消息可以是任意一种消息
              operator.add               # 规则：新值追加到旧列表，不覆盖
          ]
"""
@tool
def add(a:int,b:int)-> int:
    """
    这是一个两个整数相加的函数
    """
    return a+b

@tool
def multiply(c:int,d:int) ->int:
    """
    这是一个两个整数相乘的函数
    """
    return c*d
llm_with_tool = llm.bind_tools([add,multiply])  

def jiedian(state:State)->dict:   #工具节点
    messages =state["messages"]
    response = llm_with_tool.invoke(messages)
    return {"messages":[response]}  #注意返回值必须是 {"messages": [response]}——包在列表里。 因为 messages 字段是列表，operator.add要把"新列表"和"旧列表"相加。

def luyou(state:State)->str:  #路由函数
    ls = state["messages"][-1]
    if ls.tool_calls:
        return "tools"
    else:
        return END

#建图
from langgraph.prebuilt import ToolNode

tool_node = ToolNode([add,multiply])  #创建工具节点(和graph的普通节点创建方式不一样，实现的功能是完全相同的)

builder = StateGraph(State)  #建图

builder.add_node("model",jiedian)   #注册节点,模型节点
builder.add_node("tools",tool_node)  #路由函数返回 "tools"，所以工具节点必须注册成这个名字。

builder.add_edge(START,"model")   #连边,入口
builder.add_conditional_edges("model",luyou,{"tools":"tools",END:END}) 
builder.add_edge("tools","model")  #工具之后：回到模型（循环） 

graph =builder.compile()

from langchain_core.messages import HumanMessage
result = graph.invoke(
    {"messages":[HumanMessage(content="请使用add工具计算17+25，再使用multiply工具计算7*9")]}
)
print(result)
print(f"共{len(result['messages'])}条消息")
for m in result["messages"]:
    print(f"  {type(m).__name__}: {str(m.content)[:60]}")
    
