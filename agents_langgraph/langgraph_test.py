from agents_langgraph.graph import graph

initial_state = {
    "question": "河南神火煤电2024年的营业收入是多少？",
    "history": [],
    "evidence": [],
    "verdict": {},
    "answer": "",
    "full_question": "",
    "rounds": 0,
    "max_rounds": 2,
  }

# final = graph.invoke(initial_state)
# print(type(final))
# print("最终回答：")
# print(final["answer"])


final = graph.stream(initial_state,stream_mode="updates")  #刚跑完的节点+它更新了那几个字段
for chunk in final:
    print(chunk)

