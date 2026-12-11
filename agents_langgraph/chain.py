import json
from langchain_ollama import ChatOllama


def answer_chain(messages):
    llm = ChatOllama(
        model="qwen3:8b",
        base_url="http://localhost:11434",
        )
    return llm.invoke(messages)


#langchain版review(审核员)
def review_with_langchain(question, evidence):
    r = []
    for i,doc in enumerate(evidence):
      c= doc.get("text","")
      r.append(f"参考文献{i}:{c}")
    prompt =f"""
    你是专门审核检索结果能否回答用户问题的审核员，不要参杂任何东西。根据用户输入的问题和检索的内容，判断此检索能否回答用户的问题。输出只能是json格式，不要任何其他文字。
    如果能回答用户问题则输出：
    {{"okay": true}}
    如果不能回答用户问题则输出：
    {{"okay": false, "missing": 
    "用一个或者多个关键词说明缺少的东西,例如:缺少2023年第三季度的净利润数字,那么只需要提取:2023年第三
    季度,净利润。两个词作为missing的值"}}
    """
    message = [{"role":"system","content":prompt},{"role":"user","content":f"用户问题：{question},检索结果：{r}"},]
    response  = answer_chain(message)
    try:
        result = json.loads(response.content)
    except:
        result = {"okay":False,"missing":"审核员输出解析失败"}
    return result



#用with_structured_output(用它来固定结构化输出)
from pydantic import BaseModel
class ReviewResult(BaseModel):
    okay:bool
    missing:str=""
llm = ChatOllama(model="qwen3:8b",base_url="http://localhost:11434")
structured_llm =llm.with_structured_output(ReviewResult)
def review_with_langchain_wso(question, evidence):
    r = []
    for i,doc in enumerate(evidence):
      c= doc.get("text","")
      r.append(f"参考文献{i}:{c}")
    prompt =f"""
    你是专门审核检索结果能否回答用户问题的审核员，不要参杂任何东西。根据用户输入的问题和检索的内容，判断此检索能否回答用户的问题。
    如果能回答用户问题则输出：
    {{"okay": true}}
    如果不能回答用户问题则输出：
    {{"okay": false, "missing": 
    "用一个或者多个关键词说明缺少的东西,例如:缺少2023年第三季度的净利润数字,那么只需要提取:2023年第三
    季度,净利润。两个词作为missing的值"}},现有证据足以回答用户问题,okay 为 true,missing 必须为空字符串；只有证据不足时，才在 missing
  ▎ 中填写缺失信息的检索关键词。
    """
    message = [{"role":"system","content":prompt},{"role":"user","content":f"用户问题：{question},检索结果：{r}"},]
    result = structured_llm.invoke(message)  #此时它是ReviewResult格式，不是字典格式
    #return {"okay":result.okay,"missing":result.missing}  这样写可以，但是数据多很难写
    return result.model_dump()



#用ChatPromptTemplate来整理提示词元(它的作用是：把固定的消息结构与每次变化的数据分开，方便复用和组合。不是调用 LangChain模型的强制要求。)
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
class ReviewResult(BaseModel):
    okay:bool
    missing:str=""
llm = ChatOllama(model="qwen3:8b",base_url="http://localhost:11434")
structured_llm =llm.with_structured_output(ReviewResult)
def review_with_langchain_cpt(question, evidence):
    r = []
    for i,doc in enumerate(evidence):
      c= doc.get("text","")
      r.append(f"参考文献{i}:{c}")
    prompt =f"""
    你是专门审核检索结果能否回答用户问题的审核员，不要参杂任何东西。根据用户输入的问题和检索的内容，判断此检索能否回答用户的问题。
    如果能回答用户问题则输出：
    {{"okay": true}}
    如果不能回答用户问题则输出：
    {{"okay": false, "missing": 
    "用一个或者多个关键词说明缺少的东西,例如:缺少2023年第三季度的净利润数字,那么只需要提取:2023年第三
    季度,净利润。两个词作为missing的值"}},现有证据足以回答用户问题,okay 为 true,missing 必须为空字符串；只有证据不足时，才在 missing
  ▎ 中填写缺失信息的检索关键词。
    """
    review_prompt = ChatPromptTemplate.from_messages([
            ("system","系统提示词{prompt}"),
            ("human","用户问题{question}，检索结果：{r}"),
            ])
    message= review_prompt.invoke({"prompt":prompt,"question":question,"r":r})
    result = structured_llm.invoke(message)  
    #chain = review_prompt | structured_llm
    #result = chain.invoke({"prompt":prompt,"question":question,"r":r})  #用链替换两个invoke
    return result.model_dump()



#langchain版answer(回答员)
def answer_with_langchain(question,evidence,prefs_text="",history =None) -> str:
    r=[]
    if not evidence:
        return "你的问题暂时无法回答，请稍后再试"
    for i,c in enumerate(evidence):
        r.append(f"资料{i}:{c.get('text','')}")
    text = "\n".join(r)
    system_prompt =f"""
    你是公司智能客服，要根据检索到的参考资料组织语言回答用户问题，要和蔼可亲，参考资料是本次检索的事实来源，历史对话只用来理解用户指的是什么（比如“第三条”），两者冲突时以参考资料为准回答的内容要根据资料来，资料里面没有的东西不要说，不要胡编乱造。回答涉及具体数字时，必须核对该数字所属的年份、期间、主体是否与用户问题一致。资料中出现多年份对比（如"2025年/2024年/2023年"）时，只取用户问题所问年份的那一列，不得混用。资料若来自后续年份的报告（如用2025年报说明2024数据），表中"本年""比上年"等表述指的是报告发布年份，不是用户所问年份。引用增长率时必须核对它属于哪一年。资料中的百分比、同比等衍生指标，除非能明确确认归属年份，否则不要引用，只给出原始数值。如果无法确定数字归属，就说"资料中的年份对应关系不明确"，不要猜测。只允许归纳总结，但不许补充资料外的信息。分点总结，字数尽量控制在300字以内,其中{prefs_text}是系统用户的偏好，你要根据此偏好来回答。
    """
    if history:
        messages = history[-4:]+[{"role":"system","content":system_prompt},{"role":"user","content":f"问题：{question}\n\n参考资料：{text}"}]
    else:
        messages =[{"role":"system","content":system_prompt},{"role":"user","content":f"问题：{question}\n\n参考资料：{text}"}]
    return answer_chain(messages).content



#用ChatPromptTemplate来整理提示词元(它的作用是：把固定的消息结构与每次变化的数据分开，方便复用和组合。不是调用 LangChain模型的强制要求。)
from langchain_core.prompts import MessagesPlaceholder
def answer_with_langchain_cpt(question,evidence,prefs_text="",history =None) -> str:
    r=[]
    if not evidence:
        return "你的问题暂时无法回答，请稍后再试"
    for i,c in enumerate(evidence):
        r.append(f"资料{i}:{c.get('text','')}")
    text = "\n".join(r)
    system_prompt =f"""
    你是公司智能客服，要根据检索到的参考资料组织语言回答用户问题，要和蔼可亲，参考资料是本次检索的事实来源，历史对话只用来理解用户指的是什么（比如“第三条”），两者冲突时以参考资料为准回答的内容要根据资料来，资料里面没有的东西不要说，不要胡编乱造。回答涉及具体数字时，必须核对该数字所属的年份、期间、主体是否与用户问题一致。资料中出现多年份对比（如"2025年/2024年/2023年"）时，只取用户问题所问年份的那一列，不得混用。资料若来自后续年份的报告（如用2025年报说明2024数据），表中"本年""比上年"等表述指的是报告发布年份，不是用户所问年份。引用增长率时必须核对它属于哪一年。资料中的百分比、同比等衍生指标，除非能明确确认归属年份，否则不要引用，只给出原始数值。如果无法确定数字归属，就说"资料中的年份对应关系不明确"，不要猜测。只允许归纳总结，但不许补充资料外的信息。分点总结，字数尽量控制在300字以内,其中{prefs_text}是系统用户的偏好，你要根据此偏好来回答。
    """
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system","系统提示词：{system_prompt}"),
        (MessagesPlaceholder(variable_name="history")),  #MessagesPlaceholder：在模板中为“一组消息”留位置。
        ("human","用户问题：{question},参考资料：{text}")
    ])
    if history:
        messages = answer_prompt.invoke({"system_prompt":system_prompt,"question":question,"text":text,"history":history[-4:]})
        
    else:
        messages =answer_prompt.invoke({"system_prompt":system_prompt,"question":question,"text":text,"history":[]})
    return answer_chain(messages).content