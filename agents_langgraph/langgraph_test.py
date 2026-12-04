# from agents_langgraph.graph import graph

# initial_state = {
#     "question": "河南神火煤电2024年的营业收入是多少？",
#     "history": [],
#     "evidence": [],
#     "verdict": {},
#     "answer": "",
#     "full_question": "",
#     "rounds": 0,
#     "max_rounds": 2,
#   }

# # final = graph.invoke(initial_state)
# # print(type(final))
# # print("最终回答：")
# # print(final["answer"])


# final = graph.stream(initial_state,stream_mode="updates")  #刚跑完的节点+它更新了那几个字段
# for chunk in final:
#     print(chunk)

# final = graph.stream(initial_state,stream_mode="messages")  #token级，打字机式逐字输出
# for chunk in final:
#     print(chunk)

# from agents_langgraph.graph import run_langgraph_stream

# print("开始流式输出：")
# for token in run_langgraph_stream("公司采购审批流程"):
#   print(token, end="", flush=True)
#   print()

from agents.multi_agent_loop import run_multi_agent_stream
from agents_langgraph.graph import run_langgraph_stream

q = "公司采购审批流程"

print("=== 手写版流式 ===")
for t in run_multi_agent_stream(q):
  print(t, end="", flush=True)

print("\n\n=== LangGraph版流式 ===")
for t in run_langgraph_stream(q):
  print(t, end="", flush=True)