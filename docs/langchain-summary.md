# LangChain 学习总结

> 本文记录本项目从手写 HTTP 调用迁移到 LangChain 的过程、代码对比、踩坑记录与关键认知。
> 对应源码：`llm/ollama_client.py`、`agents/multi_agent_loop.py`、`agents_langgraph/chain.py`、`agents_langgraph/graph.py`、`api/server.py`
> 关联文档：`docs/model-calling-comparison.md`（三种模型调用方式对比）
>
> **更新说明：** 第七章记录结构化输出；第八章记录模板、历史消息占位与链式组合；第九章记录 `@tool` 从单工具、多工具分派到真实 `search_google` 包装的完整过程（9.18 起为真实业务工具实验）。旧代码与实验结果保留为演进对比，业务主链路尚未切换。

## 阅读导航

- 第一至三章：从手写 HTTP 到 LangChain 的迁移过程。
- 第四至五章：消息对象与流式输出。
- 第六章：模型调用阶段的踩坑。
- 第七章：结构化输出、返回类型、字典转换、测试结果和业务规则。
- 第八章：`ChatPromptTemplate`、`MessagesPlaceholder`、历史验证；8.13—8.19 为链式组合。
- **第九章：`@tool` 完整学习路径——工具定义/分派/循环/收尾、ToolNode 图化、两种 State 对比，以及最后的总装（主图切版 + 首轮工具选择修复）。**
- 第十至十四章：待学能力、对比摘要、项目状态、关键认知与源码索引。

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

### 8.13 链式组合 `|`：把已经会的两步接起来

本次在独立测试文件 `agents_langgraph/prompt_test.py` 学习链式组合，没有增加新的业务能力。

原来分两步执行：

```python
prompt_value = review_prompt.invoke(inputs)
review_result = structured_llm.invoke(prompt_value)
```

组合后：

```python
review_chain = review_prompt | structured_llm
review_result = review_chain.invoke(inputs)
```

两种方式的主要数据流相同：

```text
inputs：变量字典
    ↓ review_prompt
ChatPromptValue：填好的消息
    ↓ structured_llm
ReviewResult：结构化审核结果
```

**`|` 在这里是 LangChain 组件实现的组合操作，不是字符串拼接，也不是并行执行。** 可以读作“左边的输出，交给右边作为输入”。模板和结构化调用器都是可组合的 Runnable，连接后形成顺序执行的 RunnableSequence。这种组合语法也常称为 LCEL（LangChain Expression Language），先理解顺序传递，不必急着记住名称。

### 8.14 创建链与执行链是两件事

```python
review_chain = review_prompt | structured_llm
```

只是在连接步骤，**不立即填模板，也不立即请求 Ollama**。

```python
review_result = review_chain.invoke(inputs)
```

才会依次填充模板、请求模型、解析与校验结果。如果某一步抛出未处理异常，调用会失败；`|` 本身没有自动补上重试或业务兜底。

记住三个规则：

1. **左边的输出成为右边的输入，前后类型必须能衔接。**
2. **整条链的输入，要符合第一个组件的要求。**
3. **整条链的返回值，由最后一个组件决定。**

本例第一个组件是模板，因此传变量字典；最后一个组件是采用 Pydantic Schema 的结构化调用器，因此返回 `ReviewResult`。

### 8.15 实际实验与“漏传输入”的错误

创建链后，我们曾写成：

```python
review_chain = review_prompt | structured_llm
response = review_chain.invoke()  # 错误：没有提供本次输入
```

框架知道执行顺序，但不知道本次问题、证据和历史是什么。连接组件不等于替调用方准备数据。

正确做法是把之前填模板的字典交给整条链：

```python
inputs = {
    "system_prompt": "你是审核员，判断证据能否回答用户问题；不足时填写缺失关键词。",
    "question": "采购申请由谁审批？",
    "evidence": "测试资料：采购申请由部门负责人审批。",
    "history": [],
}

review_chain = review_prompt | structured_llm
response = review_chain.invoke(inputs)
print(response)
print(type(response))
print(response.model_dump())
```

以上为整理后的教学示例，需使用前文已经定义的模板与结构化模型，不代表真实公司的制度。模板占位符必须与输入键名相同。

用户实际测试沿用了税收问题的占位文本和天气历史，观察到：

```text
okay=False missing=''
<class '__main__.ReviewResult'>
{'okay': False, 'missing': ''}
```

**结论：** 链正常执行，返回类型仍为 `ReviewResult`；`model_dump()` 仍返回 dict。测试里的税收描述未经核实，不是事实依据；`okay=False` 却没有缺失说明，是原有字段语义约定的问题，不是 `|` 连接失败。

### 8.16 调试时分开写，稳定后再组合，也完全可以

用户观察到：“合成一条链后，不如分开写容易调试。”这个观察是合理的：分开执行时，可以直接打印中间的消息对象。

```python
prompt_value = review_prompt.invoke(inputs)
print(type(prompt_value))
print(prompt_value.to_messages())

review_result = structured_llm.invoke(prompt_value)
```

即使用了链，也能单独检查模板：

```python
print(review_prompt.invoke(inputs).to_messages())
```

**这一步不请求模型**，适合检查占位符、消息顺序、历史是否重复。排查消息组装不必每次都再调用大模型。

`|` 并没有删除中间步骤，只是封装了传递过程。链式调用不是比普通函数天然更正确或更快；选择清楚、易调试的形式，不为缩短代码而缩短代码。

### 8.17 审核员和回答员都能组合，但返回类型不同

| 角色 | 组合方式 | 返回值 | 后续处理 |
|---|---|---|---|
| 审核员 | `review_prompt | structured_llm` | 本例 `ReviewResult` | `.model_dump()`，保持 verdict 的字典接口 |
| 回答员 | `answer_prompt | llm` | `AIMessage` | `.content`，取得回答正文 |

这里的审核员是 `review`，不是检索员 `retrieve`。组合的是已有组件，不是说每个检索函数都必须改成链。

曾有一个疑问：“回答员只有一次 invoke，是不是用不了链？”实际上第二次调用藏在辅助函数内部：

```text
answer_prompt.invoke(变量字典)
    ↓ ChatPromptValue
answer_chain(messages)
    ↓ 辅助函数内部执行 llm.invoke(messages)
AIMessage
```

因此它也有“模板 → 模型”两个阶段。**不是数源码表面上出现几次 invoke，而是看输出能否交给下一个组件。**

另一个容易混淆的点：项目中的 `answer_chain()` 只是一个普通 Python 辅助函数。名字中含有 `chain`，不代表它自动就是 RunnableSequence。概念上的回答链应连接普通 `llm`；不要仅凭名字把辅助函数与普通模型对象混为一谈。

### 8.18 本阶段做到哪里，哪些没有做

- **已验证：** 独立实验 `review_prompt | structured_llm` 能执行，并返回 `ReviewResult`。
- **业务代码提示：** 审核员可用整条链的一次 invoke 替代“填模板 + 调模型”两步，变量键名仍按该模板的 `prompt/question/r` 来传，不能直接照搬实验里的另一组键名。
- **回答员链式组合：** 已讲解原理，用户选择暂时跳过改写；保留现有辅助函数调用，不作为错误或未完成的必改项。
- **未扩展：** 尚未学习 `StrOutputParser`、链的并行分支、重试或更复杂 Runnable 组合。

### 8.19 链式组合的一小步总结

> **`|` 决定组件怎么连接；`.invoke(输入)` 让连接好的流程真正执行。**

模板依然负责准备消息，模型依然负责生成结果，结构化解析依然在结构化调用器里。没有新添一个 Agent，也没有改变原来的业务目标。

---

## 九、`@tool`：从普通函数到一次完整工具调用

> **本阶段完成：** `@tool` 包装、工具属性与输入 Schema、`bind_tools()`、观察模型的 `tool_calls`、手动执行工具、把 `ToolMessage` 回传模型，取得第二次 `AIMessage`。
>
> **实验源码：** `agents_langgraph/tool_test.py`。本章以用户实际运行结果和保存的源码为依据；本次整理不修改、不重新运行实验代码。
>
> **范围说明：** 本次只处理一条已确认存在的 `add` 调用，尚未实现多工具分派、完整 Agent 循环、`ToolNode` 或实际 RAG/搜索工具迁移。

### 9.1 先用大白话讲清整个过程

最重要的不是装饰器语法，而是分清谁在什么时候做什么：

> **第一次问模型，模型告诉程序需要调用哪个工具、参数是什么；程序自己执行函数；再把工具执行结果告诉模型，模型据此组织答案。**

一共三步：

| 步骤 | 谁执行 | 产生什么 |
|---|---|---|
| 第一次模型调用 | Ollama 中的千问模型 | `response`，一个 `AIMessage`，包含工具请求 |
| 工具执行 | 本地 Python 程序 | `result`，本次为 `ToolMessage` |
| 第二次模型调用 | Ollama 中的千问模型 | `response_2`，另一个 `AIMessage`，包含最终回复 |

**两次模型调用，中间夹着一次 Python 工具执行。** 不是模型收到请求后自行运行你的 Python 源码。

### 9.2 对照原来的手写工具系统

原来项目需要分别准备：

- 工具实现函数，例如 `search_google(query)`。
- Pydantic 输入定义，例如 `RagInput`、`SearchInput`。
- `TOOLS` 中的名称、说明、输入 Schema。
- 执行分派：收到 `tool_use` 后，根据工具名调用真正函数。
- 结果回传：把 `tool_result` 加入消息，再调用模型。

LangChain 的 `@tool` 将函数和说明包装在一起，但不会凭空省掉“收到请求后执行工具”的过程。

| 手写版概念 | 本次 LangChain 实验 |
|---|---|
| 手写 `name` | 默认取函数名 `add` |
| 手写工具 `description` | 默认使用函数文档字符串 |
| `RagInput.model_json_schema()` | 根据函数类型推导输入模型/Schema |
| 响应中的 `tool_use` 块 | `AIMessage.tool_calls` |
| Python 分支调用真正函数 | 本次直接执行 `add.invoke(...)` |
| 发回 `tool_result` | 发回 `ToolMessage` |

这不是把原来的业务全部替换掉了，而是用一个小型加法实验观察框架如何表达同一流程。

### 9.3 第一步：`@tool` 把函数包装成什么

正确的导入位置：

```python
from langchain_core.tools import tool
```

最初的普通加法示例：

```python
@tool
def add(a: int, b: int) -> int:
    """这是一个两个整数相加的函数。"""
    return a + b
```

包装后 `add` 不再是普通 `function`，本次观察到：

```text
<class 'langchain_core.tools.structured.StructuredTool'>
```

| 信息 | 获取方式 | 默认从哪里来 |
|---|---|---|
| 工具名 | `add.name` | 函数名 |
| 工具说明 | `add.description` | 三引号文档字符串 |
| 参数属性 | `add.args` | `a: int`、`b: int` 等参数类型标注 |
| 完整输入 Schema | `add.args_schema.model_json_schema()` | 推导出的 Pydantic 输入模型 |
| 实际行为 | 执行工具时运行函数体 | Python 源码 |

本次简单函数只依赖基础类型和文档说明，**准备工具、查看这些属性时都不请求模型，也没有执行加法**。

### 9.4 用户问题：“`args` 是参数说明吗？和 `model_json_schema()` 一样吗？”

对，`args` 在这里展示输入参数的属性说明：

```python
print(add.args)
# {'a': {'title': 'A', 'type': 'integer'},
#  'b': {'title': 'B', 'type': 'integer'}}
```

它说明 `a`、`b` 是整数，**不是本次实际调用的数值**。

完整输入 Schema 则还包含对象类型、必填项等：

```python
print(add.args_schema.model_json_schema())
# 典型结构（具体标题、描述随版本和函数说明变化）：
# {
#     'type': 'object',
#     'properties': {
#         'a': {'title': 'A', 'type': 'integer'},
#         'b': {'title': 'B', 'type': 'integer'},
#     },
#     'required': ['a', 'b'],
#     ...
# }
```

因此，对本次自动推导的输入模型：

- `add.args` 主要对应完整 Schema 的 `properties` 部分。
- `add.args_schema.model_json_schema()` 更接近原来 `RagInput.model_json_schema()` 的完整结构。
- `response.tool_calls[0]["args"]` 则是某次请求的实际参数，例如 `{"a": 17, "b": 25}`。

**同样叫 args，先看它属于工具定义还是本次调用请求。**

### 9.5 第二步：绑定工具，不等于执行工具

```python
llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
llm_with_tool = llm.bind_tools([add])
```

`bind_tools` 创建带工具配置的模型调用对象，后续模型请求才会携带工具说明。绑定这一步不请求 Ollama、不执行函数，也不下载一个新模型。

本次类型输出为 `_ChatModelBinding`，它是框架实现细节，不需要背诵或依赖该内部类名。

用户曾问：“都绑定函数了，为什么还不执行？”可以这样理解：

> 你给模型的是工具说明书。模型知道“有台计算器、需要两个整数”，但还需要你的程序收到请求后真正按计算器。

这不只是“还没给权限”的问题，**程序尚未执行工具这个动作**。在本实验中，我们显式写出执行代码；以后可以由 Agent 执行器或 LangGraph 工具节点代劳，但不是 `bind_tools()` 自动代劳。

### 9.6 第一次模型响应：`AIMessage` 的正文与工具请求

```python
response = llm_with_tool.invoke("请使用add工具计算17+25")
print(type(response))
print(response.content)
print(response.tool_calls)
```

用户实际观察到的重点字段：

```python
# response 是 AIMessage，以下仅展开关键字段
content = ""
tool_calls = [
    {
        "name": "add",
        "args": {"a": 17, "b": 25},
        "id": "本次工具调用ID",
        "type": "tool_call",
    }
]
```

翻译成人话：

> 请程序执行 add，参数为 a=17、b=25。执行完告诉我结果。

**不是模型已经算出了结果，也不是整个响应为空。** `print(response.content)` 只打印出空行，真正的工具请求要从 `response.tool_calls` 读取。

### 9.7 重点复盘：`AIMessage` 只有 `content` 和 `tool_calls` 吗？

不是只有两个字段，但工具调用初学阶段先抓住这两个重点即可：

```text
response：AIMessage
├─ content              模型直接说的话
├─ tool_calls           模型提出的工具请求列表
├─ invalid_tool_calls   没有被成功解析成有效调用的记录
├─ response_metadata    提供方相关模型信息、结束原因、耗时等
├─ usage_metadata       token 用量等
└─ id                   这条消息的标识
```

**`content` 和 `tool_calls` 并列，工具请求不在 `content` 里面。**

| 可能情况 | `content` | `tool_calls` |
|---|---|---|
| 直接回答 | 正文 | `[]` |
| 只请求工具 | 可以为空 | 一条或多条调用请求 |
| 先说一句再请求工具 | 如“我先计算一下” | 一条或多条调用请求 |

因此，判断是否需要执行工具，主要看 `.tool_calls`，不能只看正文是否为空。本项目纯文本实验中的正文是字符串；在其他模型/多模态场景，`.content` 也可能是内容块列表，不应一概假定总是字符串。

另有两个不同的 ID：

- `response.id` 标识整个 AI 消息。
- `response.tool_calls[0]["id"]` 标识这条消息提出的一次工具调用。

工具结果中的 `tool_call_id` 应对应**工具调用 ID**，不是 AI 消息 ID。

### 9.8 第三步：Python 真正执行工具，两种输入各返回什么

我们曾误传整个列表：

```python
result = add.invoke(response.tool_calls)  # 本次错误：传了整张请求清单
```

本次只处理一条请求，需要从列表中取出它：

```python
tool_call = response.tool_calls[0]
```

针对实验中这个 `@tool` 函数，下列两种方式都有效，但返回形式不同：

```python
# A：只传实际参数
raw_result = add.invoke(tool_call["args"])

# B：传完整的单条 ToolCall（含 name、args、id、type）
result = add.invoke(tool_call)
```

| 传入 | 本实验返回值 | 是否保留关联 ID |
|---|---|---|
| 参数字典 `{"a": 17, "b": 25}` | 原始整数计算结果 | 否 |
| 完整单条 ToolCall | `ToolMessage` | 是，以 `tool_call_id` 保存 |

这里说的 ToolCall 是 LangChain 规范化后的有效调用结构，不是任何只有名称的普通字典。对于其他工具，其原始返回类型和包装选项也可能不同，不要只凭本例推断所有工具都返回整数。

用户还尝试过：

```python
add.invoke(response.tool_calls[0].get("args", ""))
```

字段正常存在时，它等价于传参数字典，能执行；但默认空字符串不符合本次工具参数约定。如果缺少 `args`，更应该暴露缺失问题，而不是拿空字符串悄悄替代。

### 9.9 为什么结果是 40，不是 42？

实验中，用户把函数体改成了：

```python
return a + b - 2
```

实际执行的是 `17 + 25 - 2`，所以工具结果为 `40`。这有助于观察：Python 运行了用户写的函数体，不是模型简单地心算后告诉用户 42。

**但这是一个有意不符合加法说明的测试工具**：

- 它描述为“两个整数相加”，实际却额外减去 2。
- `17 + 25 = 40` 不是正确数学结论。
- 最终模型重复工具结果，说明工具结果进入了回答，不证明模型验证了结果正确性。

正式工具的实现、说明和测试应一致。**框架能把调用串起来，不能自动修复错误的工具实现。**

### 9.10 `ToolMessage` 从哪里来？它的 `content` 是什么？

```python
result = add.invoke(response.tool_calls[0])
```

**这一行不调用大模型。** 本地 Python 执行函数后，框架把结果包装为工具消息。本次得到：

```text
content='40' name='add' tool_call_id='本次工具调用ID'
```

此时：

- `result` 是 `ToolMessage` 对象，不是单纯字符串。
- `result.content` 是结果文本 `"40"`，不是整数 40。
- `result.tool_call_id` 对应模型之前那条工具请求。

用户曾理解成：“AIMessage 里有 AI 消息和工具消息两层。”需要修正为：

> AIMessage 里面有模型正文和工具请求；程序执行后另行产生 ToolMessage。它们是不同时间生成的两个独立消息对象。

### 9.11 第四步：把结果交回模型，而不是仅打印出来

```python
messages = [
    {"role": "user", "content": "请使用add工具计算17+25"},
    response,
    result,
]
response_2 = llm_with_tool.invoke(messages)
```

这个列表按发生顺序保存三条消息：

1. 用户当初问了什么。
2. 模型之前提出了什么工具请求，保留整个 `response`。
3. 工具实际返回了什么，加入整个 `ToolMessage`。

**不要用空的 `response.content` 代替整个 response**，否则丢失工具调用记录；也不要只发送整数结果，丢失角色与关联 ID。

最终第二次响应仍是 `AIMessage`，本次观察到：

```text
content='17 + 25 = 40'
tool_calls=[]
```

本次没有新的工具请求，因此把其 `.content` 作为最终回答。**并非“第二次调用必然结束”**：其他问题可能继续请求工具，那时需要后续循环和上限控制，本次尚未实现。

### 9.12 附：本次实验源码（保留故意减 2 的行为）

下面将 `tool_test.py` 的核心过程整理在一起，移除了大段注释和无关导入。为方便复盘，补充了各变量类型的打印。它是单次调用演示，假设本次模型返回且只返回一条 `add` 工具请求，不是健壮的生产级 Agent。

```python
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

@tool
def add(a: int, b: int) -> int:
    """这是一个两个整数相加的函数。"""
    return a + b - 2  # 有意的实验改动，结果不是正确加法

print("工具类型：", type(add))
print("工具名：", add.name)
print("工具说明：", add.description)
print("参数属性：", add.args)
print("完整输入Schema：", add.args_schema.model_json_schema())

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
llm_with_tool = llm.bind_tools([add])
question = "请使用add工具计算17+25"

# 第一次请求模型：它提出工具调用，尚未执行工具
response = llm_with_tool.invoke(question)
print("第一次响应类型：", type(response))
print("模型正文：", response.content)
print("工具请求：", response.tool_calls)

# Python 执行：完整单条 ToolCall 输入，得到 ToolMessage
result = add.invoke(response.tool_calls[0])
print("工具结果类型：", type(result))
print("工具结果对象：", result)
print("工具结果文本：", result.content)

# 第二次请求模型：发送原问题、模型的请求、工具的结果
messages = [
    {"role": "user", "content": question},
    response,
    result,
]
response_2 = llm_with_tool.invoke(messages)
print("第二次响应类型：", type(response_2))
print("模型最终正文：", response_2.content)
print("新的工具请求：", response_2.tool_calls)
```

这里同样叫 `.invoke()`，但工作不一样：

| 调用对象 | 做什么 |
|---|---|
| `review_prompt.invoke(...)` | 填充消息模板，不请求模型 |
| `llm_with_tool.invoke(...)` | 请求模型，返回 AIMessage |
| `add.invoke(...)` | 执行工具，不请求模型（本例为本地加法函数） |

### 9.13 我们遇到的错误和修正

#### 错误 A：工具导入位置写错

```python
from langchain_core import tool  # 本次需改为从 tools 模块导入
from langchain_core.tools import tool  # 使用这一种
```

#### 错误 B：把消息写成集合，出现 `unhashable type: 'AIMessage'`

```python
# 错误尝试
messages = [
    {"user", "请使用add工具计算17+25"},
    {"system", response},
    {"result", result},
]
```

`{"user", "你好"}` 没有冒号，是集合，不是消息字典。尝试把 `AIMessage` 放进集合会触发不可哈希错误。

修正原则：用户问题用 `{"role": "user", "content": ...}`；已有 `response`、`result` 对象直接放入列表，不再次包集合，也不把模型的 response 改称 system，不创造 `result` 角色。

#### 错误 C：列表格式正确了，却报 `Unsupported message type: <class 'int'>`

```python
messages = [user_message, response, result]
```

列表这时没错，真正问题是前面只传了 `args`，`result` 是整数 40，不是 `ToolMessage`。

**修正执行工具那一步：传完整单条工具请求，得到 ToolMessage，再回传。** 不要仅把整数转成字符串绕过错误；角色和 `tool_call_id` 同样重要。若选择只传参数，则需另外正确构造工具结果消息，本阶段不额外展开。

#### 错误 D：以为要把工具请求再交给模型，让模型执行函数

正确顺序是：**模型提出请求 → Python 执行 → 工具结果回传模型**。不要省略中间的执行步骤，也不要把 `ToolMessage` 误认为第二次模型调用产生的结果。

### 9.14 用户问题复盘（大白话版本）

**问：绑定工具了，为什么模型不直接执行？**

答：`bind_tools` 告诉模型“你可以请求这些工具”。真正执行要由程序或执行器接手。框架有自动编排能力，但绑定本身不负责自动编排。

**问：为什么 `.content` 是空行，输出好像少了？**

答：本轮模型没有直接回答文字，而是把动作请求写在并列的 `.tool_calls` 字段。空正文不等于空响应。

**问：传 `response.tool_calls[0]` 和传里面的 `args` 都行吗？**

答：针对本例都能执行。传完整请求，返回带关联 ID 的 ToolMessage；只传 args，返回原始整数结果。下一步若要直接放进消息列表，完整请求方式更方便。

**问：ToolMessage 是 `response_2 = llm_with_tool.invoke(messages)` 返回的吗？**

答：不是。`add.invoke(完整请求)` 才产生本次 ToolMessage；第二次请求模型返回的是另一个 AIMessage。

**问：AIMessage 是不是包含“AI消息”和“工具消息”两层？**

答：不是。它包含模型正文、工具请求等字段；工具执行完另外产生独立的 ToolMessage。

**问：`result` 是内容，还是函数生成的结果？**

答：本次 result 是包装执行结果的消息对象；result.content 才是其中的结果文本。如果只传 args，result 则是原始整数。先看变量类型，再决定怎样取值。

**问：模型是不是运转了两次？**

答：对。第一次提出工作请求；中间 Python 执行；第二次根据执行结果组织回复。不是两次都在执行函数。

### 9.15 一张总表：三个变量、两种消息、一个请求列表

| 表达式 | 本例类型 | 内容/用途 |
|---|---|---|
| `add` | StructuredTool | 工具对象，包含描述、输入结构和执行逻辑 |
| `response` | AIMessage | 模型第一次响应 |
| `response.content` | str | 本次是空字符串 |
| `response.tool_calls` | list | 模型提出的调用请求清单 |
| `response.tool_calls[0]` | ToolCall 字典结构 | 第一条完整工具请求 |
| `response.tool_calls[0]["args"]` | dict | 本次实际参数 17、25 |
| `result`（完整请求方式） | ToolMessage | 程序执行工具后包装的结果消息 |
| `result.content` | 本例为 str | `"40"` |
| `response_2` | AIMessage | 模型第二次响应 |
| `response_2.content` | 本例为 str | `"17 + 25 = 40"`，这是错误工具影响的错误答案 |
| `response_2.tool_calls` | list | 本次为空，未要求继续执行工具 |

### 9.16 多工具分派：一次响应含两条请求

本阶段把实验从“一个工具”扩展到“两个工具”，验证模型选择和程序分派。

#### 9.16.1 模型选对工具了吗？——先观察，不执行

绑定 `[add, multiply]` 后提问，观察 `response.tool_calls`：

| 提问 | 模型请求的工具 | 参数 |
|---|---|---|
| 请使用 add 计算 17+25 | `add` | `a=17, b=25` |
| 请使用 multiply 计算 7*9 | `multiply` | `c=7, d=9` |
| 请使用 add 计算 17+25，再使用 multiply 计算 7*9 | **`add` 和 `multiply` 两条** | 两组参数各自正确 |

**结论：多工具绑定时，模型能按任务选择工具；一次响应可以包含多条 `tool_calls`。** 所以程序不能假设“只有一条”，也不能写死取 `[0]`。

#### 9.16.2 为什么要建“工具登记表”

程序只有一个字符串名字 `"add"`，它不知道这个字符串对应哪个 Python 工具对象。所以先建立名字到对象的对照：

```python
dengji_list = {c.name: c for c in [add, multiply]}
```

逐段理解：

```text
for c in [add, multiply]   → c 依次是 add 工具对象、multiply 工具对象
c.name                     → 读取当前工具对象的 name 属性（"add" / "multiply"）
c.name: c                  → 键是名字字符串，值是工具对象本身
```

得到：

```text
"add"      → add 工具对象     （不是字符串 "add"）
"multiply" → multiply 工具对象
```

用户当时的一个疑问：“为什么打印是 `'add': StructuredTool(name='add', ...)`，我以为是 `'add': name='add', ...`？”

原因是：**字典打印时，键显示为字符串，值显示为工具对象的文字表示，而对象表示通常带类型名 `StructuredTool(...)`。** 这不是多嵌套了一层，值就是工具对象本身。可用 `dengji_list.keys()` 确认只有 `'add'`、`'multiply'` 两个键。

#### 9.16.3 为什么不能用 if/elif 枚举工具名

曾写成：

```python
for c in response.tool_calls:
    if c["name"] == "add":
        tl = dengji_list.get("add")
    elif c["name"] == "multiply":
        tl = dengji_list.get("multiply")
```

问题：

1. **每加一个工具就要加一个分支**，循环越来越长。
2. 一次循环里如果写了两段查表，**同一条请求会被执行两次**。实验中曾因此得到 `40, 40, 61, 61` 四条重复结果。
3. 写死的字符串和工具对象类型不同，容易写出 `c["name"] == add` 这种永远为假的比较。

正确做法：**名字来自当前请求，去登记表查一次**。

```python
for c in response.tool_calls:
    tl = dengji_list.get(c["name"])
    if tl:
        res = tl.invoke(c)
        result.append(res)
    else:
        record = c["name"]
```

| 写法 | 加第三工具时 |
|---|---|
| if/elif 枚举 | 需要加分支 |
| 登记表查询 | 只在工具列表里加一项 |

#### 9.16.4 传“完整请求”，不要传整个列表

```python
res = tl.invoke(c)        # c 是列表中的一条完整 ToolCall
```

传入完整请求，返回带 `tool_call_id` 的 `ToolMessage`。两条结果分别带有对应请求的 ID，后续才能与模型请求配对。

#### 9.16.5 为什么第二次请求要放 `response` 和 `*result`

曾写成：

```python
final_result = llm_with_tool.invoke([
    {"role": "user", "content": question},
    result,
])
```

报错：

```text
TypeError: unhashable type: 'ToolMessage'
```

**原因：`result` 是列表，直接放进消息列表会形成嵌套列表。**

正确写法用 `*result` 展开：

```python
messages = [
    {"role": "user", "content": question},
    response,
    *result,
]
final_result = llm_with_tool.invoke(messages)
```

三条内容的角色：

| 消息 | 作用 |
|---|---|
| 用户消息 | 最初问了什么 |
| `response`（AIMessage） | 模型自己提出过哪些工具请求 |
| `*result`（ToolMessage…） | 每条工具请求对应的执行结果 |

**为什么不能省略 `response`**：每条工具结果靠 `tool_call_id` 与请求配对；缺少模型的请求记录，模型不知道这些结果是回应什么，也可能在严格工具协议下无法正常继续。只发“用户问题 + 工具结果”有时能拼出答案，但那是简化实验，不是标准做法。

#### 9.16.6 `tool_calls=[]` 是什么含义

最终响应：

```text
content = '计算结果如下：17 + 25 = 40  7 × 9 = 63 ...'
tool_calls = []
```

`tool_calls=[]` 表示：**本轮不再请求工具**，这是循环可以结束的条件。**不是“模型内部又插了手”或又执行了一次工具。**

#### 9.16.7 为什么模型只纠正了乘法，没纠正加法

实验工具都故意写了 `-2`，所以两个结果都错：

| 表达式 | 正确值 | 工具返回 | 模型回复 |
|---|---|---|---|
| 17 + 25 | 42 | 40 | 直接接受了 40 |
| 7 × 9 | 63 | 61 | 指出 61 与 63 有差异 |

**这不是框架按规则只挑一个纠正，而是模型自身行为不稳定：**

1. 模型会自行验算一部分数字，但不是每个都验。
2. 8B 小模型对 `17+25` 也可能算不准，或觉得 40 可接受。
3. 对 `7×9` 这类乘法口诀更有把握，所以发现了差异。

**关键结论：**

> 框架只保证 `ToolMessage` 送达模型；**不保证模型采信工具结果、不保证模型发现工具错误、也不保证模型自己的验算正确。**

正式系统中，正确性应由工具实现、程序校验和必要的人工/规则复核保证，不能用“模型看一眼”当兜底。

### 9.17 多工具分派收尾

已完成：

- 两个工具的绑定与选择观察
- 一次响应两条请求的遍历
- 登记表按名字分派
- 传完整请求得到带 ID 的 ToolMessage
- 展开结果后回传模型，取得最终回答

仍未完成：

- 不认识的工具名、参数校验失败、工具执行异常的处理
- 模型持续请求工具时的循环与次数上限
- 实际 RAG/搜索工具迁移
- LangGraph `ToolNode` 的自动执行方式

**下次从这里继续，不一次补齐。**

### 9.18 用 `tool(...)` 包装真实业务函数 `search_google`

前面 `add`/`multiply` 都是当场用 `@tool` 定义的小实验。本节第一次把**项目里真实存在的业务函数**转成 LangChain 工具。用户也指出：这是从改编排层，转向替换底层工具实现的第一步。

#### 9.18.1 为什么不新写一份 `@tool`，而是包装原函数

已经有两种做法可选：

| 做法 | 优点 | 代价 |
|---|---|---|
| 用 `tool(原函数)` 包装 | 一份实现，旧代码与新框架共用；不会改一处忘一处 | 依赖原函数自己的 docstring、类型标注和返回值约定 |
| 另写一份 LangChain 版本 | 工具描述可单独打磨 | 两份实现同时存在，行为容易漂移，维护成本上升 |

当前选择包装，原因：

1. `search_google` 已有稳定行为（`requests` + Serper）。
2. 包装能直接验证“现有函数能否被框架识别”，比复制一份快。
3. 描述缺失时，**补原函数 docstring** 比复制一份更好——所有调用方都受益。

代价也要认：`search_google` 返回 `str | None`，失败时返回 `None`。模型作为工具调用时拿到 `None` 会是什么表现，本阶段**尚未验证**，属于下一步要处理的内容。

#### 9.18.2 对已有函数如何转换

```python
from langchain_core.tools import tool
from tools.search_tool import search_google

search_google_tool = tool(search_google)
```

- `@tool` 用于**当场定义函数**时顺手装饰。
- `tool(已有函数)` 用于**函数已经存在**时转换。
- 转换后两者都是 `StructuredTool`，同样具有 `.name`、`.description`、`.args_schema`，也都能 `.invoke(...)`、被 `bind_tools(...)` 绑定。

转换前后关系：

```text
普通 Python 函数 search_google(query)
        ↓ tool(...)
StructuredTool
├─ name        = "search_google"
├─ description = 取自函数 docstring
└─ args_schema = 从 query: str 推导
```

#### 9.18.3 踩坑：没有 docstring 会直接报错

第一次转换立即失败：

```text
ValueError: Function must have a docstring if description not provided.
```

**`@tool`/`tool(...)` 要求函数必须有说明，否则模型无从得知这个工具何时该用。** 之前 `add`/`multiply` 能跑，是因为它们写了 docstring；`search_google` 原来没有。

解决：直接给**原函数**补 docstring，而不是另写一份工具：

```python
def search_google(query: str) -> str | None:
    """
    通用网络搜索。
    当需要实时信息（天气、新闻、股票）、百科常识，或内部文档中没有答案时使用。
    """
    ...
```

补完后转换成功，观察到：

```text
<class 'langchain_core.tools.structured.StructuredTool'>
search_google
通用网络搜索。
当需要实时信息（天气、新闻、股票）、百科常识，或内部文档中没有答案时使用。
```

**同一段 docstring 同时服务旧的手写 `TOOLS` 说明和新的 LangChain 工具描述**，这是包装原函数的一个实际收益。

#### 9.18.4 为什么有时可以直接运行、有时必须用 `-m`

同一个文件：

```powershell
python agents_langgraph/tool.py      # ModuleNotFoundError: No module named 'tools'
python -m agents_langgraph.tool      # 正常
```

原因在 Python 的模块搜索起点：直接运行脚本时，搜索起点是**脚本所在目录** `agents_langgraph/`，那里没有 `tools` 包；用 `-m` 运行模块时，搜索起点是**当前工作目录**（项目根），可以找到 `tools/`。

**结论：项目内跨目录 import 的文件，统一在项目根目录用 `python -m 包.模块` 运行。** 不必给每个文件都加 `sys.path` 补丁。

#### 9.18.5 绑定模型并观察工具选择

```python
llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
llm_with_tools = llm.bind_tools([search_google_tool])

response = llm_with_tools.invoke("今天上海天气怎么样？")
print(response.content)      # 空字符串
print(response.tool_calls)   # 模型要求执行 search_google
```

实际观察：

```text
content: ""
tool_call: [{'name': 'search_google',
             'args': {'query': '上海今天天气'},
             'id': '...',
             'type': 'tool_call'}]
```

模型根据工具描述正确选择了搜索工具，并把用户问题压缩成了查询词。

#### 9.18.6 为什么必须传 `response.tool_calls[0]`，不能传整个列表

曾写：

```python
result = search_google_tool.invoke(response.tool_calls)   # 错：传了列表
```

报错：

```text
pydantic_core._pydantic_core.ValidationError:
Input should be a valid dictionary or instance of search_google
input_type=list
```

用户总结得很准确：

> `tool_calls` 是一个列表，里面每个字典才描述一条完整请求：用哪个工具、传什么参数、对应哪个调用 ID。所以执行工具时要取出列表里的**那一条字典**。

正确写法：

```python
result = search_google_tool.invoke(response.tool_calls[0])
```

| 传入 | 结果 |
|---|---|
| `response.tool_calls`（列表） | 校验失败，因为工具要的是单个请求/参数字典 |
| `response.tool_calls[0]`（单条字典） | 正常执行，返回 `ToolMessage` |

**注意：前面 `add`/`multiply` 实验里偶尔传列表没报错，是因为那些工具参数简单、内部转换较宽松，并不代表列表是正确用法。真实工具参数校验一严格，问题就暴露了。** 一律传单条请求。

#### 9.18.7 回传模型后的真实结果与时效性风险

```python
messages = [
    {"role": "user", "content": "今天上海天气怎么样？"},
    response,
    result,
]
final_result = llm_with_tools.invoke(messages)
print(final_result.content)
```

工具确实返回了真实网页搜索结果（中国天气网、天气网等），最终回答也据此组织。但观察到一个重要问题：

```text
搜索结果里出现的是较早的日期，例如 “2024年06月04日” “农历十月二十”；
回答却按“今天上海的天气”来陈述。
```

**工具调用链路完全正确，但结果时效性没有被验证。** 搜索引擎可能返回缓存或历史页面，模型不会自动核对日期，直接把旧数据当成了“今天”。

这与前面“数字年份错位”属于同一类问题：

| 层次 | 是否可靠 |
|---|---|
| 工具被调用、参数正确 | ✅ 框架保证流程 |
| 返回内容是实时、正确的 | ❌ 工具与外部数据不保证 |
| 模型核对结果时效性 | ❌ 模型通常不核对 |

正式场景需要在工具侧或程序侧增加时效校验、来源标注，不能寄望模型自己发现“这是旧数据”。

#### 9.18.8 本阶段源码与运行方式

```python
from langchain_core.tools import tool
from tools.search_tool import search_google
from langchain_ollama import ChatOllama

# 原函数已有 docstring，才可被转换；否则 ValueError
search_google_tool = tool(search_google)

llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
llm_with_tools = llm.bind_tools([search_google_tool])

response = llm_with_tools.invoke("今天上海天气怎么样？")
print("content:", response.content)
print("tool_call:", response.tool_calls)

# 取列表里的单条请求执行，不能传整个列表
result = search_google_tool.invoke(response.tool_calls[0])
print("result:", result)

messages = [
    {"role": "user", "content": "今天上海天气怎么样？"},
    response,
    result,
]
final_result = llm_with_tools.invoke(messages)
print(final_result.content)
```

运行方式：

```powershell
cd "D:\python projects\agent\agent\多agent协作"
python -m agents_langgraph.tool
```

单条请求场景不需要 `*result` 展开；只有 `result` 是多条 `ToolMessage` 列表时，才用 `*result`。

### 9.19 工具失败、`None` 返回与 `status` 字段

本节只讲三件事：为什么包装失败返回、`status` 是什么、现在要不要管它。

#### 9.19.1 为什么必须处理工具失败

`search_google` 失败时返回 `None`。直接转成 LangChain 工具后，模型看到的是：

```text
content = 'null'
status  = 'success'
```

模型会把 `null` 理解成“搜索成功了，只是内容为空”，于是可能用自己的知识编答案。

包装后：

```python
@tool
def search_google_tool(query: str) -> str:
    """通用网络搜索。当需要实时信息（天气、新闻、股票）、百科常识，或内部文档中没有答案时使用。"""
    results = search_google(query)   # 只调用一次
    if results is None:
        return "网络搜索暂不可用，请告知用户稍后再试。"
    return results
```

模型看到的是明确的中文失败说明，就不会误以为“查到但为空”。**这一步解决了“模型乱编”的问题。**

注意：**原函数 `search_google` 不要改**，因为旧调用方
（`agent_loop.py` 的 `or "搜索失败"`、`multi_agent_loop.py` 的 `if web:`）
都依赖它返回 `None`。在工具层包装，影响面最小。

#### 9.19.2 `status` 是什么

`status` 是 `ToolMessage` 上的一个字段，只有两个值：

```text
success  → 工具函数正常返回了（无论返回什么内容）
error    → 工具函数抛出了异常
```

**它只看“函数有没有抛异常”，不看“返回的文字是不是失败文案”。**

实测对比：

| 工具函数的写法 | `content` | `status` |
|---|---|---|
| 正常 return 字符串（哪怕是失败文案） | 该字符串 | `success` |
| `except` 里 return 错误字符串 | 错误字符串 | `success` |
| 不捕获，异常抛到调用方 | 没有 ToolMessage | 程序自己抛异常 |
| 配置了错误处理并抛异常 | 错误信息 | `error` |

一个常见误解要纠正：**`except` 不是“抛异常”，而是“接住异常并转成返回值”。** 所以原 `aiohttp` 版本里 `except ... return f"搜索失败：{e}"`，框架仍然认为 `success`。

#### 9.19.3 现在要不要管 `status`

不用。区分两个“看”的主体：

| 谁在判断 | 看什么 | 用途 |
|---|---|---|
| 模型 | `content` 文字 | 决定怎么组织回答 |
| 程序 / 运维 | `status` | 判断工具是否故障、是否告警重试 |

当前项目里，模型读 `content` 就能正确处理失败，所以**包装方案够用**。

`status` 是投产后的工程能力：当需要程序自动发现“搜索服务坏了”，才需要让工具抛异常并配错误处理，让 `status` 变成 `error`。**这一层等真正部署、需要监控工具健康时再做。**

#### 9.19.4 一个附带的 Python 小知识

想打印函数内部的 `results` 却打不出来，是因为它只是函数局部变量，外部不可见。要看就二选一：

```python
# 方式一：在函数内部临时打印
results = search_google(query)
print("调试 results:", results)

# 方式二：单独测原函数，不经过 LangChain 工具
# python -c "from tools.search_tool import search_google; print(search_google('上海天气'))"
```

### 9.20 多轮工具循环：让模型连续调用工具

单次手写流程只能执行一轮工具。如果模型拿到结果后仍想继续调用（例如先查天气、再查穿衣建议），或者一次没查够，就需要循环。

#### 9.20.1 循环的核心判断

```text
每轮：调用模型
    ├─ tool_calls 非空 → 执行工具，把结果放进 messages，继续下一轮
    └─ tool_calls 为空 → 模型已给出最终回答，结束
```

**判断是否继续，只看 `response.tool_calls` 是否为空**，不看 `content`。

#### 9.20.2 循环写法

```python
messages = [{"role": "user", "content": "今天上海的天气怎么样？"}]

for i in range(3):                       # 必须有上限，防止死循环
    response = llm_with_tools.invoke(messages)
    print(f"[第{i+1}轮] tool_calls={len(response.tool_calls)}")

    if not response.tool_calls:
        break                            # 模型给最终答案

    messages.append(response)            # 保存模型的工具请求
    for c in response.tool_calls:
        messages.append(search_google_tool.invoke(c))   # 执行工具并保存结果

print(response.content)
```

#### 9.20.3 实测记录（真实运行）

```text
第1轮 tool_calls=1     ← 模型请求搜索工具
第2轮 tool_calls=0     ← 看到工具结果后直接作答，循环结束
```

调用时序：

```text
messages = [用户问题]
  ↓ 循环第 1 次 invoke（第 1 次调模型）
模型返回：tool_calls=1
  ↓ append(response)；执行工具；append(ToolMessage)
messages = [用户问题, 模型请求, 工具结果]
  ↓ 循环第 2 次 invoke（第 2 次调模型）
模型返回：tool_calls=0  → break
  ↓
打印 response.content（最终答案）
```

**关键认知：第二次调模型发生在循环内部。** 这正是“把工具结果交回模型”的那一步；循环外再 invoke 一次是多余的第三次调用。

#### 9.20.4 这一小步的错误与原因

| 写法 | 问题 | 正确做法 |
|---|---|---|
| `res = llm_with_tools.invoke(c)` | 用**模型**去执行工具请求，报 `ValueError: Invalid input type <class 'dict'>` | 用 `search_google_tool.invoke(c)` |
| 循环外再 `invoke(messages)` | 多了一次模型请求；且 break 时 `response` 已是最终答案 | 直接打印 `response.content` |
| 打印语句写在 `response = invoke(...)` 之前 | `NameError: name 'response' is not defined` | 打印必须放在赋值之后 |
| 循环无上限 | 模型持续请求工具会死循环 | `for i in range(N)` 设上限 |

#### 9.20.5 仍需补的缺口

- **跑满上限仍未结束**：当前会直接打印最后一次 `response.content`，可能并不是完整答案，应提示或降级处理。
- **多工具分派**：当前只调用单个 `search_google_tool`，尚未接登记表。

### 9.21 把内部检索也包装成工具，并接入多工具循环

#### 9.21.1 `retrieve_company_docs` 本来就是一个工具

容易误会的一点：**“工具”不是特指网页搜索，而是“模型可以主动调用的能力”。** 原项目 `tools/tool_definitions.py` 一开始就定义了两个：

| 工具名 | 底层函数 | 用途 |
|---|---|---|
| `retrieve_company_docs` | `retrieve_one_query` | 检索公司内部文档 |
| `search_google` | `search_google` | 网页搜索 |

原 `agent_loop.py` 也是用 if/elif 分派这两个工具。所以把内部检索包装成 `@tool`，不是新增设计，而是把已有工具迁移到 LangChain。

#### 9.21.2 列表要转成字符串：不同消费者要不同形态

`retrieve_one_query(query)` 返回 `list[str]`（多个 chunk），但工具应返回一段文本：

```python
@tool
def retrieve_company_docs(query: str) -> str:
    """检索公司内部控制手册等内部文档。当用户询问公司制度、流程、规定相关问题时使用。"""
    docs = retrieve_one_query(query)
    if not docs:
        return "未检索到相关内部文档"        # 空结果也要给说明，不要返回 None
    return "\n\n".join(docs)                 # 列表 → 拼接文本
```

这与旧代码 `result = "\n\n".join(docs)` 行为一致，只是外面套了工具壳。

| 消费者 | 需要的数据形态 | 原因 |
|---|---|---|
| LangChain 工具（给模型读） | 拼接后的**字符串** | 模型只读文本 |
| 多 Agent 的 `evidence`（给审核员判断） | 保留**列表**，逐条 `{text, source}` | 审核员要数条数、逐条检查 |

**同一个检索函数，两种消费者，两种形态——这是适配，不是重复实现。**

#### 9.21.3 多工具接入循环的四个错误

| 错误写法 | 后果 | 正确做法 |
|---|---|---|
| `bind_tools([search_google_tool])` 只绑一个 | 模型永远不知道另一个工具存在 | 绑定列表与登记表保持一致 |
| `tl(c)` | `TypeError: 'StructuredTool' object is not callable` | `tl.invoke(c)` |
| `messages.append("未知工具", name)` | `append()` 只接受一个参数 | 构造 `ToolMessage` 后 append |
| `{f.name: f for f in {a, b}}` | 外层是**集合**，去重、无序 | 用列表 `[a, b]` |

#### 9.21.4 为什么“未知工具”必须手工构造 `ToolMessage`

正常路径下，`tl.invoke(c)` 会自动返回 `ToolMessage`，直接 append 就行。

但**找不到工具时，没有任何东西能产生结果消息**。而模型每发出一个 `tool_call`，都必须收到一条对应的回复：

```text
模型：我要调用 foo（tool_call_id = abc）
程序：ToolMessage(tool_call_id="abc", content="未知工具：foo")
```

**`tool_call_id` 是回执编号**，模型靠它匹配“这条回复对应哪次请求”。缺失或对不上，严格接口会报错，宽松的模型会困惑或乱猜。

```python
from langchain_core.messages import ToolMessage
messages.append(
    ToolMessage(content=f"未知工具：{c['name']}", tool_call_id=c["id"])
)
```

另一种等价写法是给工具配置 `handle_tool_error`，让异常自动转成 `ToolMessage`；本阶段用显式构造，更直观。

### 9.22 混合消息列表：为什么没手写 HumanMessage 也能用

用户疑问：

> `messages = [{"role":"user","content":"..."}, response, result]` 里，第一个是 human、第二个是 AI、第三个是 tool，但我们从没写过 `HumanMessage(...)`、`AIMessage(...)`、`ToolMessage(...)`，模型怎么认出来的？

#### 9.22.1 三种来源不同

| 列表中的元素 | 你给的形式 | 实际身份从哪来 |
|---|---|---|
| 第 1 条 | 普通字典 `{"role":"user",...}` | LangChain 按 `role` 字段**自动转换** |
| 第 2 条 | `response` | 调用模型时就**已经是** `AIMessage` 对象 |
| 第 3 条 | `result` | 工具执行时就**已经是** `ToolMessage` 对象 |

**只有第一条需要我们“写成字典”，后两条本来就是对象。**

#### 9.22.2 框架内部会自动转换

每次 `llm.invoke(messages)`，LangChain 内部都会先调用类似 `convert_to_messages()` 的转换，把你混着放的字典和消息对象统一成标准消息。

下面是一段**可复现的验证代码**：

```python
from langchain_core.messages import convert_to_messages, ToolMessage, AIMessage

msgs = [
    {"role": "user", "content": "你好"},                                  # 普通字典
    AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1", "type": "tool_call"}]),
    ToolMessage(content="结果", tool_call_id="1"),
]

for m in convert_to_messages(msgs):
    print(f"{type(m).__name__:15} role={m.type}")
```

**实际运行输出：**

```text
HumanMessage    role=human
AIMessage       role=ai
ToolMessage     role=tool
```

这段输出说明了：**字典被自动转成了 `HumanMessage`，而本来就是对象的 AIMessage / ToolMessage 原样保留，三者可以混在同一个列表里。**

#### 9.22.3 消息角色与对象类型对照

| `role` / 对象 | 转换后的类型 | `m.type` | 通常由谁产生 |
|---|---|---|---|
| `{"role": "user"}` | `HumanMessage` | `human` | 开发者手写字典 |
| `{"role": "system"}` | `SystemMessage` | `system` | 开发者手写字典 |
| `{"role": "assistant"}` | `AIMessage` | `ai` | 一般来自模型返回 |
| `ToolMessage(...)` | `ToolMessage` | `tool` | 工具执行后产生，或手工构造 |

#### 9.22.4 什么时候必须自己构造消息对象

> **字典消息靠 `role` 自动转换；AIMessage / ToolMessage 通常由框架生成。只有“没有天然结果”的场景，才需要手工构造。**

- 正常工具执行：`tl.invoke(c)` 自动产生 `ToolMessage`，直接 append。
- 未知工具 / 执行失败：没有结果可返回，需手工 `ToolMessage(content=..., tool_call_id=...)`。
- 系统提示、用户输入：写成 `{"role": ...}` 字典即可，无需手工构造对象。

#### 9.22.5 工具调用 ID 配对：模型怎么知道哪个结果属于哪个请求

看这组实测数据：

**模型提出的两条请求：**

```text
tool_calls[0] → name='add',      id='10b47238-1838-45ea-ba49-1a0272f773d2'
tool_calls[1] → name='multiply', id='a9bf9f3b-83f5-46b9-a868-61a64bad2c32'
```

**程序执行后生成的两条结果：**

```text
ToolMessage(content='40', name='add',      tool_call_id='10b47238-1838-45ea-ba49-1a0272f773d2')
ToolMessage(content='61', name='multiply', tool_call_id='a9bf9f3b-83f5-46b9-a868-61a64bad2c32')
```

**`tool_call_id` 和请求里的 `id` 一一对应。** 模型就是靠这个知道“40 是加法的结果、61 是乘法的结果”，不会搞混。

**一个细节**：请求里的参数是 `{'d': 9, 'c': 7}`，而函数定义是 `def multiply(c, d)`——**字典顺序反了，但结果仍然正确**。因为按参数名传递（关键字参数），不看顺序。这也是 `args` 用字典而不是位置列表的原因。

#### 9.22.6 新旧写法的对比

| 旧写法（手写） | 新写法（LangChain） |
|---|---|
| 自己到 `TOOLS` 里找工具名和 schema | 工具对象自带 `.name`、`.description`、`.args_schema` |
| 自己写 `if name == ...` 分派 | 登记表 `.get(name)` |
| 自己组装 `tool_result` 字典塞回 messages | 工具返回标准 `ToolMessage`，ID 自动带上 |
| 自己保证 ID 对得上 | 框架自动填 `tool_call_id` |

**框架省掉的是“手工对齐协议”这类容易出错的杂活；业务判断仍然要你自己来写。**

### 9.23 循环的上限收尾：正常结束 vs 跑满降级

#### 9.23.1 为什么需要区分两种结束方式

```text
for i in range(max_round):
    response = llm_with_tools.invoke(messages)
    if not response.tool_calls:
        break            # 正常结束：模型给出答案
    ...执行工具...
print(response.content)  # 跑满 3 轮时，content 可能是空的
```

跑满上限时，模型最后一轮往往仍在请求工具，`content` 为空。直接打印会让用户看到空白。所以要区分：

- **正常结束**（`tool_calls` 为空）→ `response` 就是最终答案
- **跑满上限**（仍在请求工具）→ 需要降级收尾

#### 9.23.2 实现：`finished` 标记 + 无工具模型收尾

```python
finished = False
for i in range(max_round):
    response = llm_with_tools.invoke(messages)
    if not response.tool_calls:
        finished = True
        break
    messages.append(response)
    for c in response.tool_calls:
        tl = dengji_list.get(c["name"])
        if tl:
            messages.append(tl.invoke(c))
        else:
            messages.append(ToolMessage(content=f"未知工具:{c['name']}", tool_call_id=c["id"]))

if finished:
    print(response.content)              # 正常结束
else:
    print(llm.invoke(messages).content)  # 降级：用不带工具的模型收尾
```

**降级的关键：用不绑定工具的 `llm`。** 模型没有工具可调，只能基于 `messages` 里已有的内容作答。

#### 9.23.3 一个不用担心的点：循环结束时 messages 是配对的

担心过“跑满上限时，最后一条是带 `tool_calls` 的 `AIMessage`，却没有对应 `ToolMessage`”。

**在这个循环写法里不会发生。** 因为每一轮是“请求 → 立即执行 → 两条一起 append”，成对出现。跑满 3 轮后 `messages` 结构是：

```text
用户问题 → 请求1 → 结果1 → 请求2 → 结果2 → 请求3 → 结果3
```

最后一条是 `ToolMessage`，所有 `tool_call` 都有对应结果。用假对象模拟验证过：`请求的 id == 结果的 id`，全部配对。

（若是“先收集所有请求、循环外统一执行”的另一种写法，才可能出现悬空请求，那时要么不 append 该 response，要么补一条“未执行”的 ToolMessage。）

#### 9.23.4 实测结果

```text
[第1轮] tool_calls=1     ← 请求 retrieve_company_docs
[第2轮] tool_calls=0     ← 作答 → finished=True → break
```

走的是正常结束分支，未触发降级。**降级分支代码已写，但没有被实跑覆盖**——要自然构造“3 轮都请求工具”的场景不容易，属于分支覆盖问题，不是必做项。

#### 9.23.5 实现时的三个错误

| 错误写法 | 问题 |
|---|---|
| `c = 0` 写在循环内 | 每轮重置，收尾判断永远失效 |
| `if c <= max_round` 判断轮次 | `c` 被 `for c in ...` 覆盖，逻辑全乱 |
| `if "未知工具" in messages.ToolMessage` | `messages` 是列表，没有 `.ToolMessage` 属性，直接 `AttributeError` |

正确做法是用独立的 `finished` 布尔标记，循环变量与计数器分开命名。

### 9.24 关键认知：工具循环不等于“信息不足会自动补查”

用户问：

> 检索内容不足以回答问题时，模型会在 tool_calls 里再请求工具，这个应该和源码一样吧？

**不一样，而且源码更严格。**

现在这套 LangChain 循环里：

```text
模型看完工具结果 → 由模型自己决定要不要再查
    ├─ 觉得不够 → 可能再请求工具（tool_calls 非空）
    ├─ 觉得够了 → 直接作答（tool_calls 为空）
    └─ 觉得不够但不再查 → 也可能直接编答案 ⚠️
```

`bind_tools()` **只告诉模型“有哪些工具可用”，不强制它在信息不足时继续查**。

对比原版 `agent_loop.py`：

| 对比项 | 原版源码 | 当前 LangChain 循环 |
|---|---|---|
| 谁判断“够不够” | 专门的 `check_sufficiency()` | 模型自己顺带决定 |
| 是否强制补查 | 反思返回 NO 就补查 | 模型想查才查 |
| 可靠性 | 独立一次判断 | 依赖模型自觉 |

原版的做法：

```python
need_retry, new_query = check_sufficiency(messages)   # 单独问一次“能回答吗”
if need_retry:
    ...补充检索...
```

**原版是“强制反思 + 主动补查”，LangChain 循环默认是“模型自己看着办”。**

#### 9.24.1 工程上的正解

```text
LangChain 工具循环（负责生成请求、执行工具）   ← 解决“调用协议”
        +
独立审核（判断证据够不够、缺什么）             ← 解决“信息充分性”
```

这正是多 Agent 版本里 `review()` 审核员的职责。两者结合，才是完整的：

- 工具循环保证“模型能调用工具”
- 审核员保证“信息不足时一定会继续查”

**框架只保证协议层，不保证判断层。业务上的充分性判断必须单独实现。**

### 9.25 ToolNode：用官方预置节点替代手写工具循环

前文 9.20 手写的 `for c in response.tool_calls` 循环，执行、查表、构造 ToolMessage、处理未知工具全要自己写。LangGraph 提供了现成的 `ToolNode` 完成这部分。

#### 9.25.1 ToolNode 是什么、不是什么

> **ToolNode 是一个“预制的标准图节点”，专门负责执行工具。**

| 对比 | 你写的节点 `jiedian` | `ToolNode` |
|---|---|---|
| 是不是图节点 | ✅ | ✅ 一样 |
| 怎么创建 | `def` 自己写 | `ToolNode([工具1, 工具2])` |
| 内部逻辑 | 你自己决定 | 框架固定：读 tool_calls → 执行 → 返回 ToolMessage |
| 能做别的事吗 | 能 | 不能，只执行工具 |

**“特殊”只特殊在创建方式和固定职责，它在图里的地位和普通节点完全一致。**

ToolNode 内部已经内置：按 `name` 找工具、执行、生成带 `tool_call_id` 的 ToolMessage、未知工具处理、异常处理（`handle_tool_errors`）。

#### 9.25.2 输入与输出

| | 内容 |
|---|---|
| 输入 | `{"messages": [..., AIMessage(tool_calls=[...])]}` |
| 读取 | `state["messages"]` 中最后一条 AI 消息的 `tool_calls` |
| 输出 | `{"messages": [ToolMessage(...), ...]}`（只含新产生的结果） |

#### 9.25.3 关键限制：不能脱离图单独 invoke

实测直接调用会报错：

```text
ValueError: Missing required config key 'N/A' for 'tools'.
```

**ToolNode 设计为图节点，需要图提供的运行时上下文。** 必须放进 `StateGraph` 中使用。导入路径也要注意：

```python
from langgraph.prebuilt import ToolNode      # ✅
from langgraph.graph import ToolNode         # ❌ ImportError
```

#### 9.25.4 最小可用示例

```python
import operator
from typing import TypedDict, Annotated

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode


class State(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]   # 追加，不覆盖


@tool
def add(a: int, b: int) -> int:
    """两个整数相加"""
    return a + b


@tool
def multiply(c: int, d: int) -> int:
    """两个整数相乘"""
    return c * d


llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434")
llm_with_tools = llm.bind_tools([add, multiply])


def model_node(state: State) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}          # 必须是列表，配合 operator.add


def route(state: State) -> str:
    last = state["messages"][-1]
    return "tools" if last.tool_calls else END


builder = StateGraph(State)
builder.add_node("model", model_node)
builder.add_node("tools", ToolNode([add, multiply]))   # 名字必须是 "tools"

builder.add_edge(START, "model")
builder.add_conditional_edges("model", route, {"tools": "tools", END: END})
builder.add_edge("tools", "model")        # 工具执行完，回到模型（循环）

graph = builder.compile()
```

#### 9.25.5 图的流转与实测结果

```text
START → model
          ↓ route 判断
          ├─ 有 tool_calls → tools → model（循环）
          └─ 无           → END
```

`ToolNode` 只负责执行工具，**“执行完回模型”这条边必须自己加**（`add_edge("tools","model")`），否则图到工具就停了。

实测运行输出（5 条消息）：

```text
HumanMessage: 请使用add工具计算17+25，再使用multiply工具计算7*9
AIMessage:                      ← 空正文，工具请求写在 tool_calls 里
ToolMessage: 42
ToolMessage: 63
AIMessage: 17 + 25 = 42  7 × 9 = 63   ← 最终答案，tool_calls=[]
```

**第 2 条 AIMessage 为空是正常的**：那是“请求阶段”，模型只提出调用、不产出正文。最终答案在第 5 条。

#### 9.25.6 实现时的错误

| 错误 | 原因 |
|---|---|
| `from langgraph.graph import ToolNode` | 该模块没有 ToolNode，应从 `langgraph.prebuilt` 导入 |
| `builder.add_node("tool", luyou)` | 路由函数不是节点，不该 add_node；应注册 `ToolNode` |
| 节点名 `"tool"` 而路由返回 `"tools"` | 名字不匹配，条件边找不到目标 |
| `builder.add_edge("model","luyou")` | 路由函数不是节点；model 的去向由条件边决定 |
| 缺少 `builder.add_edge("tools","model")` | 工具执行后不回到模型，循环断开 |
| `ToolNode` 单独 `.invoke()` | 需要图的运行时上下文，必须放进 StateGraph |

### 9.26 两种 State 设计：流程字段型 vs 对话历史型

对比 `graph.py`（多 Agent 图）与 `tool_node_graph.py`（工具图）。

#### 9.26.1 两种设计

| | `graph.py`：`AgentState` | `tool_node_graph.py`：`State` |
|---|---|---|
| 字段数 | 8 个：`question/history/evidence/verdict/answer/full_question/rounds/max_rounds` | 1 个：`messages` |
| 数据哲学 | 状态是**流程变量**，每阶段存中间结果 | 状态是**对话历史**，消息不断追加 |
| 循环控制 | `rounds` 计数器 | 消息列表 + 条件边 |
| 适合 | 职责分明的多阶段流水线 | 对话型 / 模型自主调用工具 |

#### 9.26.2 invoke 的输入输出规则

> **图的 State 决定输入和输出的形状。进 State（字典），出 State（字典）。**

```python
# graph.py：必须给全部 8 个字段
graph.invoke({"question": q, "history": [], "evidence": [], "verdict": {},
              "answer": "", "full_question": "", "rounds": 0, "max_rounds": 2})

# tool_node_graph.py：只有 1 个字段
graph.invoke({"messages": [HumanMessage(content="...")]})
```

**顶层键必须与 State 字段名一致。** 传 `{"role":"user","content":...}` 会因找不到 `state["messages"]` 报错，因为那是“单条消息”的形状，不是 State 的形状。

#### 9.26.3 最终答案的位置不同

| 图 | 取结果 |
|---|---|
| `graph.py` | `result["answer"]` |
| `tool_node_graph.py` | `result["messages"][-1].content` |

#### 9.26.4 模型调用与图调用的区别

| 调用 | 传入 | 返回 |
|---|---|---|
| `llm.invoke(...)` | 一条消息 或 消息列表 | `AIMessage` |
| `graph.invoke(...)` | **State 字典** | **State 字典** |

**模型吃“消息”，图吃“状态”。**

#### 9.26.5 为什么不合并

技术上可以把 `messages` 和 `rounds` 放进同一个 State，但会让两类语义混在一起。保持两个图独立，各自清晰；只有在确有需要时才合并。

### 9.27 总装：把实验成果接回真实主链路

学完各个板块后，出现"学了很多但很散"的问题。原因很客观：**7 个板块都有独立实验文件，但只有 1 个图真正接进了 API。** 总装就是把这些成果接回主链路。

#### 9.27.1 第一步：主图切到最终版函数（一行导入）

`graph.py` 之前用的是旧版审核/回答函数（手拼 messages + `json.loads`），而实验里已写好更优的 cpt 版（`ChatPromptTemplate` + `MessagesPlaceholder` + 结构化输出）。切换只需改导入：

```python
# 改前
from agents_langgraph.chain import review_with_langchain, answer_with_langchain
# 改后
from agents_langgraph.chain import review_with_langchain_cpt, answer_with_langchain_cpt
```

**接口必须先验证兼容**（实测结论）：

| 函数 | 返回类型 | 节点要求 | 兼容 |
|---|---|---|---|
| `review_with_langchain_cpt(question, evidence)` | `dict` | `verdict.get(...)` | ✅ |
| `answer_with_langchain_cpt(question, evidence, prefs_text, history)` | `str` | `{"answer": result}` | ✅ |

> 注意：验证返回类型时，函数内部的调试 `print` 会输出额外内容，容易误以为返回值不对。要看清“测试代码接住的变量”是什么类型。

端到端实测通过：`rewrite → retrieve → review(okay=True) → answer`，返回 `str`，用户偏好（称呼“小罗”）生效。

#### 9.27.2 第二步：修复“第一轮永远不搜网页”

**发现的问题**：多 Agent 版的 `retrieve()` 里，网页搜索被锁在 `if hint:` 分支中：

```python
if hint:                     # 只有补充轮才搜网页
    web = search_google(...)
```

对比最初的单 Agent 源码，那里是模型 `select_tools` 自主选工具，**第一轮就能搜网页**。改成多 Agent 后，搜索能力被延后了：如果审核员第一轮就判定“够了”，网页搜索永不发生。

| | 最初单 Agent | 改前的多 Agent |
|---|---|---|
| 谁决定用搜索 | 模型 select_tools | 代码按轮次 |
| 第一轮能否搜网页 | ✅ | ❌ |
| 何时搜 | 模型觉得需要 | 审核员说“不够”后 |

**这不是“不能搜索”，是“第一轮不搜索”。**

#### 9.27.3 修复方案：第一轮也做工具选择

复用项目已有的 `select_tools()`（向量相似度匹配工具描述），第一轮按问题类型选一个工具；补充轮保持“内部 + 网页”双查兜底。

实测 `select_tools(question, top_n=1)` 的区分效果：

| 问题 | 选中工具 |
|---|---|
| 公司采购审批流程是怎样的？ | `retrieve_company_docs` |
| 公司差旅报销标准是什么？ | `retrieve_company_docs` |
| 今天上海天气怎么样？ | `search_google` |
| 神火股份2024年营业收入多少？ | `retrieve_company_docs`（向量匹配局限，靠补充轮兜底） |

> `top_n=2` 时两个工具会全部返回，因为只有两个工具，等于没筛选。所以取 `top_n=1`。

#### 9.27.4 改后的 retrieve()

```python
def retrieve(question, hint=None, max_queries=6) -> list[dict]:
    evidence = []
    if hint:                                          # 补充轮：内部 + 网页双查
        parts = re.split("[,，、 ]", hint.strip())
        queries = [p.strip() for p in parts if p.strip()]
        queries = build_search_queries(question)[:max_queries]
        for c in retrieve_evidence(question, queries):
            evidence.append({"text": c, "source": ""})
        web = search_google(f"{question}{' '.join(queries)}")
        if web:
            evidence.append({"text": web, "source": "web"})
    else:                                             # 第一轮：按工具选择决定
        queries = build_search_queries(question)[:max_queries]
        tools = select_tools(question, top_n=1)
        if not tools:                                 # 兜底：没选出来就查内部
            for c in retrieve_evidence(question, queries):
                evidence.append({"text": c, "source": ""})
        elif tools[0]["name"] == "retrieve_company_docs":
            for c in retrieve_evidence(question, queries):
                evidence.append({"text": c, "source": ""})
        elif tools[0]["name"] == "search_google":
            web = search_google(f"{question}{' '.join(queries)}")
            if web:
                evidence.append({"text": web, "source": "web"})
    return evidence
```

**关键点：**

- `select_tools` 可能返回空列表，必须先判 `if not tools`，否则 `tools[0]` 会 `IndexError`
- 补充轮无条件双查：补充轮是兜底，宁可多查不要再漏
- 第一轮精准选、补充轮宽松查，是刻意的策略差异

#### 9.27.5 三场景实测

```text
第一轮-制度题: 10 条, source=['']            ← 只查内部文档
第一轮-天气题: 1 条,  source=['web']          ← 只搜网页
补充轮-带hint: 10 条, source=['', 'web']      ← 内部 + 网页都查
```

端到端：

```text
制度题：rounds=0，10 条内部证据，okay=True → 采购流程回答
天气题：rounds=0，1 条网页证据，okay=True → 直接给出天气
```

**天气题第一轮就搜到了真实天气，不再绕路。** 方案达成。

#### 9.27.6 这一节踩的坑

| 问题 | 原因 |
|---|---|
| 补充轮只剩 web，内部检索消失 | 改代码时误删了 `retrieve_evidence` 三行，补充轮只搜网页 |
| 测试显示旧行为 | 编辑器改了但没保存，磁盘文件还是旧版；用 `sed`/`grep` 核对磁盘内容才能确认真实状态 |
| `tools[0]` 崩溃风险 | `select_tools` 匹配失败返回 `[]`，需先判空 |

#### 9.27.7 一个重要的认知修正

用户曾以为“源码里所有东西都能用 LangChain 改”。实际：

> **框架解决的是协议与编排（消息结构、工具调用、状态流转）；业务判断（该不该搜、够不够、选哪个工具）仍然要自己设计。**

`ToolNode` 适合“模型自主决定调什么工具”的场景；而多 Agent 图**刻意限制**了模型的选择权（检索员只检索、回答员只回答）。**所以 ToolNode 不适合直接塞进主图**——那是架构倒退回“单 Agent 自由发挥”。

### 9.28 今天收尾与下次起点

今天已完成：

- 多工具绑定与按名字分派
- 真实业务函数 `search_google` 包装成 `@tool` 并完成单次调用闭环
- 失败返回 `None` 的包装处理，让模型看到明确说明而不是 `null`
- 理解 `status` 只反映“是否抛异常”，当前阶段不需要处理
- **多轮工具循环（最多 3 轮，`tool_calls` 为空即结束）**
- **把 `retrieve_company_docs` 也包装成工具，并接入多工具循环分派**
- 理解混合消息列表的自动转换（字典 → HumanMessage，对象原样保留）
- **循环上限收尾（`finished` 标记 + 无工具模型降级）**
- **认清：工具循环只保证调用协议，不保证“信息不足会自动补查”**
- **ToolNode 替代手写工具循环（State + 模型节点 + ToolNode + 条件边，实跑通过）**
- **两种 State 设计对比：流程字段型 vs 对话历史型**
- **总装：主图切到 cpt 版审核/回答函数（端到端验证通过）**
- **修复“第一轮永远不搜网页”：首轮用 `select_tools` 按问题类型选工具，补充轮双查兜底（三场景实测通过）**

尚未处理：

- 参数校验失败、工具抛异常的错误处理与 `status='error'` 配置
- `chain.py` 中多份重复函数（3 个 review、2 个 answer 版本）尚未收敛
- 用独立审核强化“信息充分性判断”
- Checkpointer 状态持久化 / 人工介入（按需再学）
- 前端页面与 LangGraph 版接口联调

**下次可从“清理重复函数”或“前端联调”开始，一次只做一小步。**

---

## 十、后续待学习的能力

| 能力 | 当前状态 | 后续目标 |
|---|---|---|
| `with_structured_output` | 已完成基础实验和审核员接入；当前返回 dict 给图使用 | 异常处理、字段关系校验、失败重试与评估 |
| `ChatPromptTemplate` / `MessagesPlaceholder` | 已完成模板、结构化审核连接和回答员历史占位独立验证 | 模板回答员接入图；模板与模型的顺序组合基础已学 |
| `@tool` / `ToolNode` | 已完成实验、多工具分派、真实工具包装、`None` 兜底、多轮循环、上限收尾、ToolNode 图化；主图已切 cpt 版并修复首轮工具选择 | 收敛重复函数、独立审核补足充分性、Checkpointer |
| `StrOutputParser` | 尚未使用 | 将聊天消息转换为便于下游使用的文本 |
| Runnable 链式组合 | 已验证 `review_prompt \| structured_llm`，理解输入输出衔接；回答员改写暂时跳过 | 后续再学输出解析器和复杂组合，不强制把所有调用改成链 |
| Retriever 接口 | 保留现有混合检索 | 了解统一检索接口，不为框架而重写业务 |

**目前已学习模型调用、图中消息流式、结构化输出、聊天提示词模板和历史消息占位基础；不等于整个 LangChain 已学完。**

---

## 十一、三种调用方式对比（摘要）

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

## 十二、当前项目状态

### 12.1 已完成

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
| `@tool` 单工具实验闭环 | ✅ 用户运行记录验证：模型请求 → Python 执行 → ToolMessage → 模型再次响应；未迁移实际业务工具 |

### 12.2 对比验证

| 测试 | 结果 |
|---|---|
| 原版 `review` vs `review_with_langchain` | 输出格式一致 |
| 原版 `answer` vs `answer_with_langchain` | 内容结构一致 |
| 手写流式 vs LangGraph 流式 | 都能逐段输出 |
| `structured_llm.invoke()` 的类型 | 返回本次定义的 `ReviewResult` 实例 |
| `result.model_dump()` 的类型 | 返回普通 dict，下游可继续使用 `.get()` |
| `okay=True` 与 `missing` 的关系 | 实测既出现过非空说明，也出现过空字符串；因此补充语义规则，尚未增加程序级校验 |

### 12.3 保留的双版本

```text
/chat                 → run_multi_agent（手写版）
/chat/stream          → run_multi_agent_stream（手写版流式）
/chat/langgraph/stream → run_langgraph_stream（LangGraph + LangChain 流式）
```

**三个接口并存，方便对比和回退。**

---

## 十三、关键认知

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

7. **工具绑定、请求、执行、结果回传是四个动作**
   - `bind_tools()` 不自动执行 Python 函数
   - AIMessage 的 `content` 与 `tool_calls` 并列；ToolMessage 是执行工具后另外产生的消息
   - 工具执行成功与最终事实正确性不是一回事，错误工具结果也可能被模型直接采用

---

## 十四、参考源码

- **LangChain 版零件**：`agents_langgraph/chain.py`
- **LangGraph 图**：`agents_langgraph/graph.py`
- **State 定义**：`agents_langgraph/state.py`
- **原版手写调用**：`llm/ollama_client.py`
- **原版多 Agent**：`agents/multi_agent_loop.py`
- **API 接口**：`api/server.py`
- **结构化输出实验**：`agents_langgraph/langgraph_test.py`（本阶段用于观察 `ReviewResult` 和 `model_dump()`）
- **工具实验**：`agents_langgraph/tool_test.py`（本阶段单工具闭环，故意采用 `a+b-2` 验证执行链路）
- **旧版工具描述与 Schema**：`tools/tool_definitions.py`
- **旧版工具执行与回传**：`agents/agent_loop.py`
- **模板实验**：`agents_langgraph/prompt_test.py`
- **模板版回答员**：`agents_langgraph/chain.py` 中的 `answer_with_langchain_cpt()`；图当前仍使用 `answer_with_langchain()`
- **三种方式对比**：[model-calling-comparison.md](model-calling-comparison.md)
- **LangGraph 学习总结**：`agents_langgraph/c.md`
- **Git 分支**：`feat/langgraph-version`

---

*文档创建时间：2026-12-03*
*基于 LangChain 1.2.17、langchain-ollama 1.2.0、LangGraph 1.1.10 整理*
*后续会随学习进度更新*
