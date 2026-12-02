"""
question :用户问题（字符串）
evidence :检索到的证据列表（{text, source}这种格式）
history :历史聊天记录（列表形式）
verdict :审核结果（{"okay":False,"missing":"审核员输出解析失败"}）
answer：最终回答
full_question：改写后的问题
rounds：已经补充检索了几轮
prefs_text：用户偏好文本
max_rounds：最大补充检索轮数
"""

from typing import TypedDict   #给字典规定应该有那些键，以及每个键是什么类型
class AgentState(TypedDict):   
    question :str
    history :list[dict]
    evidence:list[dict]
    verdict :dict
    answer :str
    full_question :str
    rounds :int
    max_rounds :int
