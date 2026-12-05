# LangChain 学习总结

> 本文记录本项目从手写 HTTP 调用迁移到 LangChain 的过程、代码对比、踩坑记录与关键认知。
> 对应源码：`llm/ollama_client.py`、`agents/multi_agent_loop.py`、`agents_langgraph/chain.py`、`agents_langgraph/graph.py`、`api/server.py`
> 关联文档：`docs/model-calling-comparison.md`（三种模型调用方式对比）
>
> **更新说明：** 第七章记录结构化输出；本次新增第八章，记录提示词模板、历史消息占位及实际验证。前文旧代码保留为演进对比，不要求继续沿用。

## 阅读导航

- 第一至三章：从手写 HTTP 到 LangChain 的迁移过程。
- 第四至五章：消息对象与流式输出。
- 第六章：模型调用阶段的踩坑。
- 第七章：结构化输出、返回类型、字典转换、测试结果和业务规则。
- **第八章：本次重点——`ChatPromptTemplate`、`MessagesPlaceholder`、输入输出类型和历史验证。**
- 第九至十三章：待学能力、对比摘要、项目状态、关键认知与源码索引。

---

## 一、为什么引入 LangChain

项目早期为了绕开 Ollama 兼容层的 502 问题，所有模型调用都是手写 `requests.post`：

```python
response = requests.post(
    f"{OLLAMA_BASE_URL}/v1/messages",
    headers={
        "Content-Type": "application/json",
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
    },
    json=payload,
    timeout=120,
)
response.raise_for_status()
data = response.json()
text = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
return "\n".join(text)
```

**问题：**

| 问题 | 表现 |
|---|---|
| 代码重复 | `chat`、`chat_with_system`、`chat_with_tools`、`chat_stream_text`、`chat_stream_with_tools` 每个函数都要重写一遍 HTTP 细节 |
| 手动解析 | 状态码、JSON、content 块逐层剥离 |
| 流式解析 | 自己写 `iter_lines()` + `data: ` 前缀判断 + `text_delta` 提取 |
| 换模型成本高 | 换厂商要改 URL、headers、payload、解析逻辑 |

LangChain 把"调模型"这件事标准化了。

---

## 二、LangChain 替换了什么

### 2.1 替换前（手写 requests）

```python
def chat_with_system(messages: list[dict], system: str = "") -> str:
    payload = {
        "model": MODEL_NAME,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
    }
    if system:
        payload["system"] = system
    response = requests.post(
        f"{OLLAMA_BASE_URL}/v1/messages",
        headers={
            "Content-Type": "application/json",
            "x-api-key": API_KEY,
            "anthropic-version": "2023-06-01",
        },
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    text = []
    for block in data.get("content", []):
        if block.get("type") == "text":
            text.append(block.get("text", ""))
    return "\n".join(text)
```

### 2.2 替换后（LangChain）

```python
from langchain_ollama import ChatOllama

def answer_chain(messages):
    llm = ChatOllama(
        model="qwen3:8b",
        base_url="http://localhost:11434",
    )
    return llm.invoke(messages)
```

调用方：

```python
return answer_chain(messages).content
```

**变化：**

| 原来手写 | LangChain 接管 |
|---|---|
| 拼 URL | 构造 `ChatOllama` 时传一次 `base_url` |
| 拼 headers | 框架处理 |
| 拼 payload | 框架处理 |
| 解析响应 dict | 直接 `.content` |
| 取 text 块 | 直接 `.content` |

**没变：**

- 提示词内容
- 调用逻辑（还是构造 messages 列表）
- 返回结构（`answer` 返回字符串，`review` 返回 dict）

---

## 三、实际改造过程

### 3.1 改造顺序

```text
第 1 步：验证 ChatOllama 能连通
         → llm.invoke("你好") → AIMessage
         → 确认 .content 是字符串

第 2 步：改造审核员 review
         → review_with_langchain(question, evidence)
         → llm.invoke(messages) + json.loads(response.content)
         → 对比测试：原版和 LangChain 版输出一致

第 3 步：改造回答员 answer
         → answer_with_langchain(question, evidence, prefs_text, history)
         → llm.invoke(messages).content
         → 对比测试：两版内容结构一致

第 4 步：接入 LangGraph 节点
         → review_node 调用 review_with_langchain
         → answer_node 调用 answer_with_langchain

第 5 步：实现 token 级流式输出
         → run_langgraph_stream() 用 graph.stream(mode="messages")
         → 过滤 metadata["langgraph_node"] == "answer"
         → yield message.content

第 6 步：新增 API 接口
         → /chat/langgraph/stream
         → 保留原 /chat/stream 做对比

第 7 步：改造审核员的结构化输出
         → 定义 ReviewResult（Pydantic）
         → llm.with_structured_output(ReviewResult)
         → structured_llm.invoke(messages) 返回 ReviewResult 对象
         → result.model_dump() 转成 dict，保持图中 verdict 的接口不变
         → 理解“字段类型正确”不等于“业务判断正确”
```

### 3.2 代码结构

```text
agents_langgraph/
├── state.py      # State 定义（TypedDict）
├── chain.py      # LangChain 版零件：review_with_langchain、answer_with_langchain
├── graph.py      # LangGraph 图：节点 + 边 + 流式封装
└── langgraph_test.py  # 测试文件
```

**分层原则：**

```text
chain.py        负责"怎么调模型"      （零件）
graph.py        负责"流程怎么走"      （编排）
state.py        负责"数据长什么样"    （结构）
```

---

## 四、`AIMessage` 与 `AIMessageChunk`

### 4.1 `llm.invoke()` 返回 `AIMessage`

```python
AIMessage(
    content='你好，我是通义千问……',
    additional_kwargs={},
    response_metadata={
        'model': 'qwen3:8b',
        'total_duration': 8160370600,
        ...
    },
    id='lc_run--01a239c9-...',
    tool_calls=[],
    usage_metadata={
        'input_tokens': 16,
        'output_tokens': 175,
        'total_tokens': 191
    }
)
```

**关键属性：**

| 属性 | 内容 |
|---|---|
| `.content` | 回答正文（字符串） |
| `.response_metadata` | 模型元信息 |
| `.usage_metadata` | token 用量 |
| `.tool_calls` | 工具调用列表 |

### 4.2 `graph.stream(mode="messages")` 返回元组

每次 yield 出来的是：

```python
(
    AIMessageChunk(content='的', ...),      # 第一个：消息片段对象
    {'langgraph_node': 'answer', ...}        # 第二个：元数据字典
)
```

**元组解包：**

```python
for chunk in graph.stream(initial_state, stream_mode="messages"):
    message, metadata = chunk          # 解包
    if metadata.get("langgraph_node") == "answer":
        yield message.content
```

### 4.3 `AIMessage` = 所有 `AIMessageChunk` 合并

| | `AIMessageChunk` | `AIMessage` |
|---|---|---|
| `content` | 一小段（一个字/词） | 完整回答 |
| 来源 | `stream()` | `invoke()` |
| 数量 | 很多个 | 一个 |

---

## 五、LangGraph 流式的两种模式

| 模式 | 每次 yield 内容 | 适用 |
|---|---|---|
| `stream_mode="updates"` | 刚跑完的节点名 + 它更新的字段 | 显示进度："正在检索…" |
| `stream_mode="messages"` | `(AIMessageChunk, metadata)` | token 级逐字输出 |

### 5.1 `updates` 模式的输出

```python
{'rewrite': {'full_question': '...'}}
{'retrieve': {'evidence': [...], 'rounds': 0}}
{'review': {'verdict': {'okay': False, 'missing': '...'}}}
{'retrieve': {'evidence': [...], 'rounds': 1}}
{'answer': {'answer': '完整回答'}}
```

**只能看到节点级更新，不是逐字输出。**

### 5.2 `messages` 模式的输出

```python
(AIMessageChunk(content='小', ...), {'langgraph_node': 'answer', ...})
(AIMessageChunk(content='罗', ...), {'langgraph_node': 'answer', ...})
(AIMessageChunk(content='为您', ...), {'langgraph_node': 'answer', ...})
...
```

**需要节点内部使用 LangChain 模型对象才能捕获 token。**

### 5.3 关键区别

```text
graph.invoke()      → 等整张图跑完，返回最终 State
graph.stream(updates) → 每个节点跑完发一次
graph.stream(messages) → 模型每生成一个 token 发一次
```

---

## 六、踩坑记录

### 6.1 `invoke()` 的参数名是 `input`，不是 `messages`

```python
llm.invoke(messages=message)      # ❌ TypeError: missing 1 required positional argument: 'input'
llm.invoke(message)               # ✅ 位置参数
llm.invoke(input=message)         # ✅ 关键字参数
```

**查看函数签名：**

```python
import inspect
print(inspect.signature(llm.invoke))
# (input: 'LanguageModelInput', config: 'RunnableConfig | None' = None, *, stop=None, **kwargs)
```

### 6.2 消息列表是一个字典写一个 role

```python
# ❌ 错误：同一个字典里写了两个 role，后一个覆盖前一个
messages = [{
    "role": "system",
    "content": system_prompt,
    "role": "user",                    # ← 覆盖了 system
    "content": f"问题：{question}"
}]

# ✅ 正确：两个独立字典
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"问题：{question}"}
]
```

### 6.3 system 消息要放在 user 前面

```python
# ✅ 推荐顺序
messages = [
    {"role": "system", "content": "你是..."},
    {"role": "user", "content": "..."}
]
```

### 6.4 直接运行子目录文件会找不到包

```powershell
python agents_langgraph/test_llm.py       # ❌ ModuleNotFoundError: No module named 'agents'
python -m agents_langgraph.test_llm        # ✅ 从项目根目录运行
```

### 6.5 `ChatOllama` 每次调用都新建开销不大，但建议模块级创建

```python
# 推荐：模块级创建一次
llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")

def answer_chain(messages):
    return llm.invoke(messages)
```

### 6.6 函数重名冲突

`chain.py` 和 `multi_agent_loop.py` 里都有 `answer` 函数，如果同时 import 会冲突。

**建议命名区分：**

```python
# multi_agent_loop.py
def answer(...) -> str:

# chain.py
def answer_with_langchain(...) -> str:
```

---

## 七、`with_structured_output`：审核员结构化输出专题

> **学习进度：已掌握基础用法。** 本阶段完成了结构定义、结构化调用、返回类型辨认和字典转换，并用本地模型做了小实验。尚未实现严格的字段关系校验、异常兜底和自动重试。不能把“测试成功一次”理解成“以后永远不会失败”。
>
> 本节以 `agents_langgraph/chain.py` 的审核员和 `agents_langgraph/langgraph_test.py` 的独立实验为依据。代码示例用于对照学习，不代表本阶段已经实现所有工程保护措施。

### 7.1 为什么审核员需要结构化输出

回答员需要的是一段自然语言，审核员需要的却是程序可以据此做判断的数据：

```python
{"okay": False, "missing": "采购审批权限,付款流程"}
```

图中的路由函数依赖这些字段：

```python
verdict = state.get("verdict", {})
if verdict.get("okay"):
    # 进入回答节点
    ...
```

因此，审核员不能只说“我觉得资料够了”。它必须按约定提供 `okay` 和 `missing`，并让字段类型可检查。

**结构化输出的目的不是让回答更好看，而是让模型输出更容易被程序可靠消费。**

### 7.2 原来怎么做：普通模型 + JSON 文本 + 手工解析

第一版 LangChain 审核员的核心处理如下：

```python
response = answer_chain(messages)  # 内部是 llm.invoke(messages)

try:
    result = json.loads(response.content)
except:
    result = {"okay": False, "missing": "审核员输出解析失败"}

return result
```

数据类型依次变化：

```text
messages：消息列表
    ↓ 普通 llm.invoke(messages)
AIMessage：聊天响应对象
    ↓ response.content
str：例如 '{"okay": true}'
    ↓ json.loads(...)
dict：例如 {'okay': True}
    ↓ return
交给 LangGraph，更新 state["verdict"]
```

这里要自己承担两件事：

1. 在提示词中要求模型输出 JSON。
2. 解析 JSON，并处理解析失败。

而且，**JSON 能解析成功，也不等于结构符合审核约定**。例如 `json.loads()` 可以成功解析一个列表，或者解析出 `{"okay": "false"}`；它不会自动保证 `okay` 是布尔值、`missing` 是字符串。

### 7.3 现在怎么做：声明数据结构，让框架解析和校验

先定义审核结果的结构：

```python
from pydantic import BaseModel

class ReviewResult(BaseModel):
    okay: bool
    missing: str = ""
```

逐行理解：

| 代码 | 含义 |
|---|---|
| `class ReviewResult(BaseModel)` | 定义一个 Pydantic 数据模型，描述审核结果 |
| `okay: bool` | 声明审核是否通过，未提供默认值，因此是必填字段 |
| `missing: str = ""` | 声明缺失信息是字符串；构造或校验对象时，未提供该字段可使用默认空字符串 |

**注意：** Pydantic 默认可能对部分输入做类型转换，并不等于开启了严格类型模式。此处先学习基础模型，不把它当成所有数据错误的绝对屏障。

再从普通聊天模型创建结构化调用器：

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3:8b",
    base_url="http://localhost:11434",
)

structured_llm = llm.with_structured_output(ReviewResult)
```

最后调用：

```python
result = structured_llm.invoke(messages)
return result.model_dump()
```

新数据流：

```text
ReviewResult 类：声明想要的输出结构
    ↓ llm.with_structured_output(ReviewResult)
structured_llm：带结构约束与解析逻辑的调用器
    ↓ structured_llm.invoke(messages)
框架内部：调用模型 → 解析响应 → Pydantic 校验
    ↓
ReviewResult 对象：okay=True missing=''
    ↓ result.model_dump()
普通 dict：{'okay': True, 'missing': ''}
    ↓
原来的审核节点和条件路由继续使用，不必改成对象属性访问
```

### 7.4 `with_structured_output` 是固定用法吗？会立即调用模型吗？

它是 LangChain 聊天模型提供的方法，但**具体模型集成支持哪些方式，需要看对应实现**。

```python
structured_llm = llm.with_structured_output(ReviewResult)
```

这行的含义是：

> 基于 `llm`，创建一个以 `ReviewResult` 为输出结构的可调用流程。

此时是在**准备调用规则**，不是请求模型生成答案；真正的请求发生在之后的 `.invoke(messages)`。

| 对象 | 可以怎样理解 | `.invoke()` 返回什么 |
|---|---|---|
| `llm` | 普通聊天模型对象 | `AIMessage` |
| `structured_llm` | 模型绑定结构要求后，再组合解析器形成的 Runnable（可调用流程） | 本例默认返回 `ReviewResult` |

`structured_llm` 只是变量名，可以改名；`with_structured_output` 才是框架方法名。

**原来的 `llm` 没有因此失去普通调用能力**。它仍可用来生成自由文本，也不需要为每一种输出结构重新下载一套模型。两者可以使用同一 Ollama 服务和同一 `qwen3:8b`。

### 7.5 底层如何约束输出：不要混淆三种方式

本次核对的已安装 `ChatOllama` 方法签名包含：

```python
llm.with_structured_output(
    ReviewResult,
    method="json_schema",
    include_raw=False,
)
```

`method="json_schema"` 是此次安装版本的默认值；项目代码目前省略了它，使用默认行为。

| 方式 | 核心思路 | 需要注意 |
|---|---|---|
| `json_schema` | 将结构转换为 JSON Schema，通过 Ollama 的 `format` 请求参数指导/约束生成，再解析校验 | 依赖服务端支持；本次使用此方式 |
| `function_calling` | 通过工具调用参数承载结构化结果，再解析 | 依赖模型的工具调用能力 |
| `json_mode` | 请求生成 JSON 格式，再解析 | JSON 格式合法不代表符合全部字段约定，通常仍需在提示中解释目标结构 |

**本节“直接返回 `ReviewResult`”有前提：传入的是 Pydantic 类，且使用默认 `include_raw=False`。** 如果传入 JSON Schema 字典等其他结构，返回类型可能是字典；如果使用 `include_raw=True`，返回的会是包含 `raw`、`parsed`、`parsing_error` 等信息的外层字典。不要把本次示例推广成“所有结构化调用都返回同一种对象”。

### 7.6 改造前后对照

| 环节 | 原来的审核员 | 本次结构化审核员 |
|---|---|---|
| 输出结构 | 主要写在 prompt 中 | 用 `ReviewResult` 声明 |
| 模型调用 | `answer_chain(messages)` → 普通模型 | `structured_llm.invoke(messages)` |
| 第一层返回 | `AIMessage` | `ReviewResult` 对象 |
| 取内容 | `response.content` | `result.okay`、`result.missing` |
| 手动 JSON 解析 | `json.loads(response.content)` | 不再需要自己调用 |
| 字段校验 | 需自己另写检查 | 框架组合的 Pydantic 解析器进行校验 |
| 最终交给图 | `dict` | `result.model_dump()` 得到的 `dict` |
| 失败处理 | 原版有兜底 | 当前学习版暂未加异常处理，不代表框架自动兜底 |

**“不用手写 `json.loads`”不代表没有解析，而是把解析与校验交给了框架。**

### 7.7 为什么不能继续照搬 `answer_chain(messages)`？

已有辅助函数的作用是：

```python
def answer_chain(messages):
    llm = ChatOllama(
        model="qwen3:8b",
        base_url="http://localhost:11434",
    )
    return llm.invoke(messages)
```

它固定调用的是**普通模型**，所以返回 `AIMessage`。

仅仅在其他地方定义一个 `ReviewResult` 类，或者创建 `structured_llm`，不会自动改变这个函数内部使用的对象。

```text
answer_chain(messages)
    → 它内部仍然调用 llm.invoke
    → AIMessage

structured_llm.invoke(messages)
    → 调用带结构要求和解析器的流程
    → ReviewResult
```

这不是说辅助函数不能复用，而是：**当前这个辅助函数只封装普通调用，没有接收 schema 或结构化调用器。** 以后可以另行设计可复用的封装；本阶段先分开调用，更容易看清返回类型。

- 回答员：需要自然语言，仍可使用 `answer_chain(messages).content`。
- 审核员：需要结构化判断，使用 `structured_llm.invoke(messages)`。

**选择不同调用方式，是因为输出需求不同，而不是因为调用了不同的底层模型。**

### 7.8 返回值为什么不是字典？为什么 `.content` 不行？

我们第一次写成：

```python
result = structured_llm.invoke(messages)
return result.content
```

问题在于：**`result` 已经不是 `AIMessage`，而是 `ReviewResult` 实例。**

测试中打印的形式：

```text
okay=True missing=''
```

这只是对象的打印表示，不是字典，也不是 JSON 字符串。

| 操作 | `AIMessage` | `ReviewResult` | 普通字典 |
|---|---|---|---|
| `.content` | 取聊天内容 | 不存在该字段 | 不使用这种方式 |
| `.okay` | 不是本例聊天对象的审核字段 | 可读取布尔值 | 不能用属性方式读取键 |
| `.missing` | 不是本例聊天对象的审核字段 | 可读取字符串 | 不能用属性方式读取键 |
| `["okay"]` | 不是该对象的访问方式 | 不能这样下标访问 | 可用 |
| `.get("okay")` | 不提供此字典接口 | 不提供此字典接口 | 可用 |
| `.model_dump()` | 也可序列化消息对象，但字段是消息结构 | 转成包含审核字段的字典 | 已经是字典，不需要此转换 |

因此，在本项目中要区分：

```python
response = llm.invoke(messages)
# 普通聊天：response.content

result = structured_llm.invoke(messages)
# 结构化审核：result.okay、result.missing
```

### 7.9 为什么不能直接 `return result` 给后面的图？

**直接返回对象本身并非 Python 语法错误。** 如果调用方也按 `ReviewResult` 使用它，可以返回对象。

但是我们原来的图和路由约定了 `verdict` 是字典：

```python
verdict = state.get("verdict", {})
missing = verdict.get("missing", "")
```

把 `ReviewResult` 直接放进去，路由执行 `.get()` 时就会报错：

```text
AttributeError: 'ReviewResult' object has no attribute 'get'
```

所以本次采用**内部用对象校验、对外保持字典接口**的策略：

```python
# 方式一：显式选出字段
return {"okay": result.okay, "missing": result.missing}

# 方式二：Pydantic v2 提供的转换方法，本项目最终选用
return result.model_dump()
```

| 方式 | 好处 | 要注意 |
|---|---|---|
| 手动构造字典 | 明确控制对外字段 | 新增字段时可能需要同步修改 |
| `model_dump()` | 自动导出所有字段，代码简洁 | 将来模型新增字段，默认也会一起导出 |

对当前只包含布尔值和字符串的 `ReviewResult`，`model_dump()` 得到：

```python
{"okay": True, "missing": ""}
```

**不要把它与 `model_dump_json()` 混淆**：后者返回 JSON 字符串，不是字典，不适合直接交给现在使用 `.get()` 的路由。

### 7.10 我们做过的最小测试

下面是对学习实验的整理，可独立观察类型和转换结果：

```python
from pydantic import BaseModel
from langchain_ollama import ChatOllama

class ReviewResult(BaseModel):
    okay: bool
    missing: str = ""

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
structured_llm = llm.with_structured_output(ReviewResult)

messages = [
    ("system", "你是审核员，判断检索结果能否回答问题"),
    ("human", "用户问题：公司采购流程是什么？\n检索结果：采购流程包括计划编制、请购审批、供应商管理、合同签订、验收付款。"),
]

result = structured_llm.invoke(messages)

print("返回类型:", type(result))
print("转换为字典:", result.model_dump())
print("result:", result)
print("okay:", result.okay)
print("missing:", repr(result.missing))
```

在直接执行测试文件时，观察到过：

```text
返回类型: <class '__main__.ReviewResult'>
result: okay=True missing='未提及询价/比价/招标等细分环节，但已覆盖采购流程核心步骤'
okay: True
missing: '未提及询价/比价/招标等细分环节，但已覆盖采购流程核心步骤'
```

另一次观察到：

```text
返回类型: <class '__main__.ReviewResult'>
{'okay': True, 'missing': ''}
result: okay=True missing=''
okay: True
missing: ''
```

`__main__.ReviewResult` 表示这个类在当前直接运行的脚本中定义；如果从 `chain.py` 导入，显示的模块路径会不同，不影响它是 `ReviewResult` 实例。

**这些实验验证了返回类型和转换方法，不证明审核判断永远正确，也不证明提示词规则每次都会遵守。**

### 7.11 为什么 `okay=True` 时，有时还有 `missing`？

结构定义只声明了两个字段，并没有声明它们之间的条件关系：

```python
okay: bool
missing: str = ""
```

因此以下两种对象在当前结构下都可以成立：

```python
ReviewResult(okay=True, missing="")
ReviewResult(okay=True, missing="还没提到询价细节，但核心内容够用")
```

模型可能把 `missing` 理解成“任何尚未提及的细节”，而不是“导致问题无法回答的关键缺口”。于是就会出现：它认为足够回答，同时仍补上一段说明。

**默认空字符串不代表强制清空**：如果模型提供了一个非空字符串，Pydantic 不会仅因 `okay=True` 就自动把它改成空字符串。

本次在审核提示词中补充了业务约定：

> 现有证据足以回答用户问题时，okay 为 true，missing 必须为空字符串；只有证据不足时，才在 missing 中填写缺失信息的检索关键词。

这条规则指导模型理解字段；它不是程序级强制约束。

| 层次 | 负责什么 | 示例 |
|---|---|---|
| 结构与类型 | 字段名称、必填项、字段类型 | `okay` 为布尔值，`missing` 为字符串 |
| 业务关系 | 字段之间如何配合 | `okay=True` 时 `missing` 应为空 |
| 事实判断 | 证据到底够不够回答 | 资料是否真的覆盖采购审批要求 |

Pydantic 校验可帮助处理第一层。第二层如果需要严格保证，可另写对象级校验或程序规则；第三层仍需要证据质量、评估和必要的复核，不能只靠 Schema。

**当前路由先判断 `okay`，因此 `okay=True` 时会直接进入回答节点，不会因为非空 `missing` 继续检索。** 这是流程优先级，不是字段语义已经一致。

### 7.12 异常处理：本阶段先不加，但不要误以为框架全包了

当前学习版保留：

```python
result = structured_llm.invoke(messages)
return result.model_dump()
```

这是有意先学习正常路径。可能出现的失败仍包括：

- Ollama 没启动、连接超时。
- 服务端不支持选用的结构化输出方式。
- 模型响应被截断，解析失败。
- 响应字段不满足 Pydantic 校验要求。

**`with_structured_output` 不会自动把上述失败都变成 `{"okay": False, "missing": "审核员输出解析失败"}`，也不等于自动重试。** 底层可能自带部分请求重试，但解析失败后的重试、业务兜底与路由策略仍需另行设计。

如果调用抛出异常，而本节点和图都没有处理，图执行可能中断。后续再学习区分连接错误、解析错误和业务不足，不能把它们全部当成“缺少检索资料”。

### 7.13 本次改造的踩坑清单

| 我们遇到的问题 | 为什么不对 | 本次怎么调整 |
|---|---|---|
| `structured_llm.invoke()` 后取 `result.content` | 返回的是 `ReviewResult`，不是 `AIMessage` | 读取 `.okay` / `.missing` 或调用 `.model_dump()` |
| 以为 `return result` 返回的也是字典 | 对象的打印形式不等于对象类型 | 用 `type(result)` 确认，再转换为 dict |
| 想直接沿用普通 `answer_chain()` 得到结构化结果 | 辅助函数内部仍调用普通 `llm.invoke()` | 审核员改用结构化调用器，回答员保留自由文本调用 |
| 以为 `missing: str = ""` 会在通过时自动清空 | 默认值只用于未提供字段的情况，不是条件规则 | 在 prompt 明确字段关系；严格校验留待后续 |
| 以为结构化输出后不用考虑失败 | 解析校验是被封装了，不是失败被消除了 | 本阶段暂不加兜底，文档明确生产化时仍需处理 |

补充源码观察：当前 `chain.py` 仍保留了两个同名 `review_with_langchain` 定义。Python 在加载模块时，后面的结构化版本会覆盖前面的手写解析版本；这不是自动做对比，也不是根据情况选择。后续整理时可以移走旧版或改名，本次笔记更新不修改源码。

### 7.14 这一阶段记住五句话

1. **普通 `llm.invoke()` 返回聊天响应，结构化调用返回符合指定结构的数据。** 返回类型仍要看传入 schema 和选项。
2. **`with_structured_output()` 准备结构化调用流程，`.invoke()` 才真正发起请求。**
3. **本例 `ReviewResult` 是对象，不是 dict；不能继续取 `.content` 或调用 `.get()`。**
4. **用 `model_dump()` 转成字典，是为了继续兼容原来的 State 和条件路由。**
5. **结构正确、业务语义正确、事实正确，是三件不同的事。**

---

## 八、`ChatPromptTemplate` 与 `MessagesPlaceholder`：消息模板专题

> **本阶段完成：** 模板基础实验、审核员模板接入、回答员模板独立验证（有历史、无历史、空证据）。没有增加新的业务功能，也没有在此次验证中修改业务源码。
>
> **源码现状：** 回答员的模板实验版命名为 `answer_with_langchain_cpt()`，保留了普通版 `answer_with_langchain()`。当前 `graph.py` 仍调用普通版，不能把“模板函数独立测试通过”写成“整张图和 API 已切换到模板版”。

### 8.1 为什么要用模板：不是为了迎合 `AIMessage`

模板就像一张预先印好的表格：先规定格式，再填每次变化的内容。

- **固定消息结构**：先放 system 规则，再放历史，最后放当前 human 问题与资料。
- **变化的数据**：这次的问题、这次检索的资料、用户偏好、之前的聊天记录。

原来的写法本来就能调用模型：

```python
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"问题：{question}\n\n参考资料：{text}"},
]
response = llm.invoke(messages)
```

引入模板不是为了让输入“变成 AIMessage”。**输入消息和模型回答不需要是同一种对象。** 模板主要帮助固定消息结构、复用占位符，并与其他 LangChain 组件组合；它本身不保证模型更准确。

### 8.2 三个名字各在什么阶段

| 名称 | 大白话 | 谁产生它 |
|---|---|---|
| `ChatPromptTemplate` | 还没填完的消息表格 | `ChatPromptTemplate.from_messages(...)` |
| `ChatPromptValue` | 已经填好、准备交给模型的消息集合 | 模板的 `.invoke(变量字典)` |
| `AIMessage` | 模型生成的完整聊天响应 | 普通聊天模型的 `.invoke(...)` |

如果使用结构化调用器，最后返回的是本例的 `ReviewResult`，不是 `AIMessage`：

```text
变量字典 → 模板.invoke → ChatPromptValue
                              ├─ 普通模型.invoke → AIMessage → .content
                              └─ 结构化调用.invoke → ReviewResult → .model_dump()
```

**两个对象都有 `invoke`，不代表都在请求模型。** 模板是在填空，模型调用器才负责请求模型。

### 8.3 从最小实验开始：模板只负责准备输入

```python
from langchain_core.prompts import ChatPromptTemplate

review_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是审核员，判断证据能否回答用户问题"),
    ("human", "用户问题：{question}，证据：{evidence}"),
])

prompt_value = review_prompt.invoke({
    "question": "采购申请由谁审批？",
    "evidence": "测试资料：采购申请由部门负责人审批。",
})

print(type(prompt_value))
print(prompt_value)
```

以上内容是教学测试数据，不代表真实公司的审批制度。

返回类型为 `ChatPromptValue`，其中包含 `SystemMessage` 和 `HumanMessage`。**仅执行到这里不需要 Ollama，也不会得到审核结论。**

接到已定义好的结构化调用器后，才生成审核结果：

```python
review_result = structured_llm.invoke(prompt_value)
print(type(review_result))
print(review_result.model_dump())
```

实验中曾得到 `okay=False, missing=''`。这说明消息链路连通，但提示词没有完整说明“不够时要填写缺失关键词”；不能仅凭结构化结果就认为业务语义完整。

### 8.4 消息角色与占位符名字不是一回事

```python
review_prompt = ChatPromptTemplate.from_messages([
    ("system", "系统提示词：{prompt}"),
    ("human", "用户问题：{question}，检索结果：{r}"),
])
```

| 位置 | 示例 | 含义 |
|---|---|---|
| 元组第一个位置 | `system`、`human` | 谁在说、这是什么角色的消息 |
| 内容花括号里 | `prompt`、`question`、`r` | 哪些地方等待填入数据 |

填充时必须对应花括号里的名字：

```python
message = review_prompt.invoke({
    "prompt": prompt,
    "question": question,
    "r": r,
})
```

特别理解这一项：

```python
"question": question
```

- 左边带引号：模板占位符的名字。
- 右边不带引号：现有变量，读取它保存的实际内容。

不能传 `{"system": ..., "human": ...}` 来填上面的模板，因为模板需要的键是 `prompt`、`question`、`r`。

### 8.5 为什么模板消息里不先加 f-string

```python
# 先由 Python 立即替换变量
("human", f"用户问题：{question}")

# 保留空位，之后由模板 invoke 填充
("human", "用户问题：{question}")
```

两种处理时间不同。前一种不是绝对不能使用，但不符合本次“固定结构与变量分离”的练习目标。

另外，如果先把包含 JSON 示例的大段规则插进模板，示例里的花括号可能被模板误当成新占位符。**将整段规则通过 `{prompt}` 或 `{system_prompt}` 作为变量值传入，不会把值中的花括号再次递归解析成模板变量。**

当前代码中的 `system_prompt = f"""...{prefs_text}..."""` 可以继续保留：它先生成规则字符串，之后通过 `{system_prompt}` 这个模板变量传入。并非整份代码都不能使用 f-string。

### 8.6 审核员模板接入后的完整类型流

```text
question：字符串
r：格式化后的证据字符串列表
prompt：审核规则字符串
      ↓ review_prompt.invoke({"prompt": prompt, "question": question, "r": r})
ChatPromptValue
      ↓ structured_llm.invoke(message)
ReviewResult
      ↓ result.model_dump()
dict，继续供 state["verdict"] 和路由使用
```

已有测试输入“采购申请由谁审批？”和“采购申请由部门负责人审批。”，返回：

```python
{'okay': True, 'missing': ''}
```

这验证了模板与结构化调用的连接，不代表审核员对所有问题都有正确判断。

### 8.7 为什么 `history + ChatPromptValue` 不行

曾写成：

```python
message = answer_prompt.invoke(...)
messages = history[-4:] + message
```

`history[-4:]` 是列表，`message` 是 `ChatPromptValue` 对象，不能直接进行列表相加。

可以先调用 `.to_messages()` 取得消息列表再手动组装，但本阶段选择更直观的方式：**在模板里为历史消息留一个位置。**

### 8.8 `MessagesPlaceholder`：插入一组消息，而不是一段文字

```python
from langchain_core.prompts import MessagesPlaceholder

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "系统提示词：{system_prompt}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "用户问题：{question}，参考资料：{text}"),
])
```

对比：

| 写法 | 发生什么 |
|---|---|
| human 文本中的普通 `{history}` | 将历史格式化成一段文本，属于当前 human 消息的内容 |
| `MessagesPlaceholder(variable_name="history")` | 把历史列表插入为多条真正的消息，保留用户/助手角色 |

例如历史输入：

```python
history = [
    {"role": "user", "content": "列出三个采购环节"},
    {"role": "assistant", "content": "1.计划编制 2.请购审批 3.供应商管理"},
]
```

占位符会把它转换成 `HumanMessage`、`AIMessage`，而不是把整个列表打印进一条 human 消息。**不需要手动把 Redis 存储的角色名改成 LangChain 类名。**

### 8.9 没有历史时为什么要传 `[]`

当前占位符默认不是可选的。因此填充字典里需要有 `history`：

```python
messages = answer_prompt.invoke({
    "system_prompt": system_prompt,
    "question": question,
    "text": text,
    "history": history[-4:] if history else [],
})
```

这是对现有两个 `if/else` 分支的等价整理，现有直白写法也正确，不要求改成一行。

- 有历史：插入最近四条消息。四条是消息条数，不总能等同于完整两轮对话。
- 无历史：传 `[]`，不插入历史消息，也不会额外生成空消息。
- 不传该键：当前默认写法会报缺失变量错误。

框架也支持 `optional=True` 等设置，但本次没有使用；先保持“始终传入列表”的明确约定。

### 8.10 本次独立验证结果

测试对象为 `answer_with_langchain_cpt()`，使用人为构造的简短制度和历史，不查询 Redis、不跑 RAG、不改业务源码。

**第一层：只检查消息结构。** 临时在测试进程中替换模型调用入口，捕获传入对象，检查后恢复。这个检查不依赖模型是否听话。

| 场景 | 实际结果 |
|---|---|
| 无历史 | `SystemMessage → HumanMessage` |
| 六条旧历史，取最近四条 | `SystemMessage → HumanMessage → AIMessage → HumanMessage → AIMessage → HumanMessage` |
| 偏好 | `称呼：小罗` 保留在 system 消息中 |
| 问题和证据 | 均出现在最后的当前 human 消息中 |
| 空证据 | 返回固定话术，不调用模型 |

有历史场景中的六条最终消息分别是：一条 system、四条历史、一条当前 human。检查了旧历史内容没有丢失角色，也没有重复字符串化进当前问题。

**第二层：调用实际本地 Ollama。** 两种历史场景都返回了非空字符串，回答都提到了测试资料中规定的“采购负责人审批”；有历史时能围绕“第三条”的供应商管理继续回答。

测试资料是：

> 测试制度：新增供应商由业务员核查资质，经采购负责人审批后加入合格供应商名单。

**质量边界：** 模型曾说“无其他部门参与”，但资料只陈述了这段审批流程，不能据此证明其他部门绝不参与。这次验证证明模板、历史和调用链连通，不证明回答没有任何过度推断。

**此次未验证：** 模板版经由整张 LangGraph 图、FastAPI 或前端的端到端表现。当前图仍调用普通版 `answer_with_langchain()`，模板实验函数尚未接替它。

### 8.11 这一步遇到的错误与原因

| 尝试 | 原因 | 调整方向 |
|---|---|---|
| 角色写成 `"question"`、`"r"` | 把变量名字误当消息角色 | 使用 system/human 等合法消息角色 |
| `.invoke(ChatPromptTemplate)` | 传的是类，不是填空数据 | 传占位符名字与实际值组成的字典 |
| `.invoke({"system": ..., "human": ...})` | 键名没有对应 `{prompt}` 等占位符 | 键名匹配花括号里的名字 |
| 模板消息先用 f-string 填满 | 混淆 Python 立即填充与模板延迟填充 | 先留普通字符串占位符，再 invoke |
| `history[-4:] + message` | 列表与 `ChatPromptValue` 对象不能直接相加 | 用消息占位符，或显式转成消息列表 |
| 占位符后漏逗号 | 列表元素未正确分隔，可能产生运行时错误 | 每个模板元素之间用逗号 |
| 占位符和 human 中的 `{history}` 同时保留 | 历史既作为消息又作为文本出现两遍 | 只在消息占位符插入历史 |
| 无历史分支不传 `history` | 当前占位符要求提供该变量 | 传空列表 `[]` |

### 8.12 一小步总结

1. **模板负责准备输入，模型负责生成输出；不是为了让输入与 `AIMessage` 长得一样。**
2. **角色决定“谁说”，占位符决定“填什么”。**
3. **普通占位符填内容，消息占位符插入多条消息。**
4. **模板 `invoke` 返回 `ChatPromptValue`；普通模型返回 `AIMessage`；结构化调用返回本例 `ReviewResult`。**
5. **结构验证、模型调用验证、图/API 端到端验证是不同范围，测试结论不能混用。**

---

## 九、后续待学习的能力

| 能力 | 当前状态 | 后续目标 |
|---|---|---|
| `with_structured_output` | 已完成基础实验和审核员接入；当前返回 dict 给图使用 | 异常处理、字段关系校验、失败重试与评估 |
| `ChatPromptTemplate` / `MessagesPlaceholder` | 已完成模板、结构化审核连接和回答员历史占位独立验证 | 模板回答员接入图；后续学习模板与模型的链式组合 |
| `@tool` 工具定义 | 工具仍用手写定义和调用 | 理解工具封装、模型绑定与实际执行的区别 |
| `StrOutputParser` | 尚未使用 | 将聊天消息转换为便于下游使用的文本 |
| Runnable 链式组合 | 已接触结构化调用器，但尚未手写管道 | 理解 `prompt | llm | parser` |
| Retriever 接口 | 保留现有混合检索 | 了解统一检索接口，不为框架而重写业务 |

**目前已学习模型调用、图中消息流式、结构化输出、聊天提示词模板和历史消息占位基础；不等于整个 LangChain 已学完。**

---

## 十、三种调用方式对比（摘要）

完整对比见 `docs/model-calling-comparison.md`。

| 维度 | Anthropic SDK | requests | LangChain |
|---|---|---|---|
| 封装程度 | 高 | 低 | 高 |
| 可控性 | 低 | 高 | 中 |
| 代码量 | 少 | 多 | 少 |
| 换厂商成本 | 高 | 高 | 低 |
| 流式支持 | SDK 自带 | 手写 | 框架自带 |
| 适合场景 | 官方 API | 兼容层/自建服务 | 多模型切换/复杂应用 |

**本项目演进：**

```text
阶段 1：Anthropic SDK（chat()）→ 遇到 Ollama 兼容层 502
阶段 2：requests 手写（chat_with_system 等）→ 绕过 502，但代码重复
阶段 3：LangChain（chain.py）→ 统一调用、原生流式
```

**每种方式都不是"更高级"，而是针对不同问题的取舍。**

---

## 十一、当前项目状态

### 11.1 已完成

| 项目 | 状态 |
|---|---|
| `ChatOllama` 连通 | ✅ |
| `review_with_langchain` | ✅ 已从普通调用 + JSON 解析迁移到结构化调用，转换为 dict 后交给图 |
| `answer_with_langchain` | ✅ 普通模型调用测试通过；表述可能与原版不同，不代表事实正确性已全面验证 |
| `ReviewResult` 与 `.model_dump()` | ✅ 独立测试验证了对象类型、字段访问和字典转换 |
| 审核员模板 | ✅ 模板填充后接结构化模型，用户测试返回 `{'okay': True, 'missing': ''}` |
| 回答员模板 `answer_with_langchain_cpt` | ✅ 有历史、无历史、空证据独立验证通过；尚未接替图中回答员 |
| LangGraph 节点接入 LangChain 版函数 | ✅ |
| token 级流式输出（`stream_mode="messages"`） | ✅ 逐字打印成功 |
| `/chat/langgraph/stream` API 接口 | ✅ |

### 11.2 对比验证

| 测试 | 结果 |
|---|---|
| 原版 `review` vs `review_with_langchain` | 输出格式一致 |
| 原版 `answer` vs `answer_with_langchain` | 内容结构一致 |
| 手写流式 vs LangGraph 流式 | 都能逐段输出 |
| `structured_llm.invoke()` 的类型 | 返回本次定义的 `ReviewResult` 实例 |
| `result.model_dump()` 的类型 | 返回普通 dict，下游可继续使用 `.get()` |
| `okay=True` 与 `missing` 的关系 | 实测既出现过非空说明，也出现过空字符串；因此补充语义规则，尚未增加程序级校验 |

### 11.3 保留的双版本

```text
/chat                 → run_multi_agent（手写版）
/chat/stream          → run_multi_agent_stream（手写版流式）
/chat/langgraph/stream → run_langgraph_stream（LangGraph + LangChain 流式）
```

**三个接口并存，方便对比和回退。**

---

## 十二、关键认知

1. **LangChain 的价值不在"调模型"，而在统一接口、流式、工具、结构化输出**
   - 单独调一个模型，手写 requests 也能做
   - LangChain 帮你省的是"换模型、加流式、加工具"这些重复劳动

2. **LangChain 和 LangGraph 相辅相成**
   - LangChain 提供零件（模型、Prompt、工具、解析器）
   - LangGraph 负责编排（State、节点、边、流式）
   - 两者在同一个分支、同一个目录下配合使用

3. **不需要全部重写**
   - 现有 `retrieve` 的检索、重排能力可以继续复用
   - 它内部的查询扩写仍会调用模型，不应误认为整个检索员完全没有模型调用
   - 按学习目标逐步替换，避免同时改动全部业务能力

4. **流式输出需要两层配合**
   - LangChain 模型支持流式（`ChatOllama`）
   - LangGraph 的 `stream_mode="messages"` 捕获 token
   - 两者结合才能逐字输出

5. **踩坑是学习的一部分**
   - `invoke()` 参数名是 `input` 不是 `messages`
   - 消息列表一个字典写一个 role
   - 子目录文件要用 `-m` 方式运行

6. **结构化输出不是万能正确性保证**
   - 本例结构化调用返回 `ReviewResult`，再用 `.model_dump()` 保持下游 dict 接口
   - Schema 校验不自动证明证据充分，也不自动保证 `okay` 与 `missing` 的业务关系
   - 失败处理与自动重试仍需要明确设计

---

## 十三、参考源码

- **LangChain 版零件**：`agents_langgraph/chain.py`
- **LangGraph 图**：`agents_langgraph/graph.py`
- **State 定义**：`agents_langgraph/state.py`
- **原版手写调用**：`llm/ollama_client.py`
- **原版多 Agent**：`agents/multi_agent_loop.py`
- **API 接口**：`api/server.py`
- **结构化输出实验**：`agents_langgraph/langgraph_test.py`（本阶段用于观察 `ReviewResult` 和 `model_dump()`）
- **模板实验**：`agents_langgraph/prompt_test.py`
- **模板版回答员**：`agents_langgraph/chain.py` 中的 `answer_with_langchain_cpt()`；图当前仍使用 `answer_with_langchain()`
- **三种方式对比**：[model-calling-comparison.md](model-calling-comparison.md)
- **LangGraph 学习总结**：`agents_langgraph/c.md`
- **Git 分支**：`feat/langgraph-version`

---

*文档创建时间：2026-12-03*
*基于 LangChain 1.2.17、langchain-ollama 1.2.0、LangGraph 1.1.10 整理*
*后续会随学习进度更新*