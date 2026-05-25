# 第三部分：Agent 智能体篇

> 预计学习时间：2-4 个月 | 目标：掌握"让 AI 自主完成任务"

---

## 前言：从工具到 Agent

在前两部分中，你学会了让模型"回答问题"和"调用工具"。但这些场景中，**人类始终是决策者**——你问什么，模型答什么；你让它调什么工具，它就调什么。

**Agent（智能体）的根本不同在于：它能自主规划和执行多步骤任务。**

```
传统 LLM 应用:
  人类提问 → 模型回答 → 结束（一轮对话）

Agent:
  人类提目标 → Agent 规划步骤 → 执行步骤1 → 观察结果 
              → 调整计划 → 执行步骤2 → ... → 达成目标
              
  人类只给目标，Agent 自己想办法达成
```

**举个例子：**

```
任务: "帮我调研一下 vLLM 和 SGLang 的性能差异，写一份对比报告"

传统方式（人类主导）:
1. 你自己去搜索 vLLM 的 benchmark
2. 你自己去搜索 SGLang 的 benchmark
3. 你自己整理对比
4. 你问 LLM 帮你润色文字

Agent 方式（AI 主导）:
Agent 自主执行:
1. 思考: "我需要收集两个框架的性能数据"
2. 行动: 搜索 "vLLM benchmark 2025"
3. 观察: 获得 vLLM 的吞吐、延迟数据
4. 思考: "还需要 SGLang 的数据"
5. 行动: 搜索 "SGLang benchmark 2025"
6. 观察: 获得 SGLang 的性能数据
7. 思考: "数据收集完毕，开始对比分析"
8. 行动: 整理对比表格 + 写结论
9. 输出: 完整的对比报告
```

---

## 第 10 章：Agent 基础与核心循环

### 10.1 Agent 的定义

**Agent（智能体）** 是一个能够：
1. **感知**环境（接收输入、观察工具执行结果）
2. **推理**决策（分析当前状态，决定下一步行动）
3. **行动**执行（调用工具、生成内容）
4. **学习**改进（从反馈中调整策略）

的自主系统。

### 10.2 Agent 的核心架构

```
┌──────────────────────────────────────────────┐
│                  Agent 系统                    │
│                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │   大脑    │  │   记忆   │  │   工具    │  │
│  │  (LLM)   │  │ (Memory) │  │  (Tools)  │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  │
│       │              │              │        │
│       └──────────────┼──────────────┘        │
│                      │                       │
│              ┌───────▼───────┐               │
│              │   规划模块    │               │
│              │  (Planning)   │               │
│              └───────────────┘               │
│                                              │
└──────────────────────────────────────────────┘
```

**四大组件详解：**

| 组件 | 作用 | 实现方式 |
|------|------|---------|
| LLM（大脑） | 理解、推理、决策 | GPT-4/Qwen3/Claude 等 |
| Memory（记忆） | 记住对话历史和学到的知识 | 短期: 对话窗口；长期: 向量数据库 |
| Tools（工具） | 与外部世界交互 | 函数调用、API、代码执行等 |
| Planning（规划） | 制定和调整计划 | Prompt 策略（ReAct/CoT等） |

### 10.3 Agent vs Chatbot vs Copilot

| 特征 | Chatbot | Copilot | Agent |
|------|---------|---------|-------|
| 主动性 | 被动回答 | 辅助建议 | 主动执行 |
| 多步推理 | 单轮 | 有限多轮 | 持续多步 |
| 工具使用 | 无/极少 | 有但人工触发 | 自主决定 |
| 目标驱动 | 无明确目标 | 用户实时指导 | 给定目标后自主运行 |
| 典型产品 | 客服机器人 | GitHub Copilot | Devin, Claude Agent |

### 10.4 Agent 的核心循环

几乎所有 Agent 都遵循一个基本循环：

```python
"""Agent 核心循环的伪代码"""

def agent_loop(goal: str, tools: list, max_steps: int = 10):
    """
    goal: 用户给定的目标
    tools: 可用工具列表
    max_steps: 最大步数（防止死循环）
    """
    memory = []  # 对话/思考记录
    
    for step in range(max_steps):
        # 1. 思考：基于目标和历史，决定下一步
        thought = llm.think(goal, memory, tools)
        
        # 2. 判断：是否已完成目标？
        if thought.is_final_answer:
            return thought.answer
        
        # 3. 行动：执行选定的工具
        action_result = execute_tool(thought.action, thought.action_args)
        
        # 4. 观察：记录结果
        memory.append({
            "thought": thought,
            "action": thought.action,
            "observation": action_result
        })
    
    return "达到最大步数，任务未完成"
```

### 10.5 Agent 发展历程简述

```
1950s-1990s: 符号 AI Agent
  - 基于规则的专家系统
  - 手动编写 if-else 决策树
  - 局限: 无法处理未预见的情况

2000s-2010s: 强化学习 Agent
  - 通过奖励信号学习策略
  - AlphaGo、Atari 游戏 Agent
  - 局限: 需要大量训练，泛化能力差

2022-now: LLM Agent
  - 用大语言模型作为"大脑"
  - 通过 Prompt 赋予推理和规划能力
  - 优势: 通用、灵活、能理解自然语言指令
  - 代表: AutoGPT, Claude Agent, Devin
```

### 10.6 本章小结与学习检查

- [ ] 能区分 Agent、Chatbot、Copilot 的本质区别
- [ ] 能说出 Agent 的四大核心组件
- [ ] 理解 Agent 核心循环（思考→行动→观察）
- [ ] 了解从符号 AI 到 LLM Agent 的发展脉络

**推荐资源：**
- 📖 Hello-Agents · 第1章：智能体初识
- 📖 Hello-Agents · 第2章：Agent发展历史
- 📄 综述：*A Survey on Large Language Model based Autonomous Agents* (2023)

---

## 第 11 章：经典 Agent 范式

### 11.1 三大经典范式概览

| 范式 | 核心思想 | 适用场景 | 一句话总结 |
|------|---------|---------|-----------|
| ReAct | 思考与行动交替进行 | 简单多步任务 | "想一步做一步" |
| Plan-and-Execute | 先制定完整计划再执行 | 复杂可分解任务 | "谋定而后动" |
| Reflexion | 执行后反思，从错误中学习 | 需要试错的任务 | "吃一堑长一智" |

### 11.2 ReAct：Reasoning + Acting

#### 11.2.1 ReAct 的核心思想

ReAct 让 Agent 在"思考"和"行动"之间交替进行：

```
Thought（思考）: 分析当前状态，决定下一步该做什么
Action（行动）:  执行一个具体操作（调用工具）
Observation（观察）: 获取行动的结果
... 循环直到任务完成
```

**具体示例：**

```
问题: "Qwen3-235B 用了多少训练数据？训练数据是 GPT-3 的多少倍？"

Thought 1: 我需要查找 Qwen3-235B 的训练数据量
Action 1: search("Qwen3-235B training data size")
Observation 1: Qwen3 使用约 36 万亿 tokens 训练

Thought 2: 现在需要查找 GPT-3 的训练数据量
Action 2: search("GPT-3 training data tokens")
Observation 2: GPT-3 使用 300B (3000亿) tokens 训练

Thought 3: 我可以计算倍数了：36T / 0.3T = 120 倍
Action 3: calculator("36000000000000 / 300000000000")
Observation 3: 120.0

Final Answer: Qwen3-235B 使用约 36 万亿 tokens 训练，
是 GPT-3 (3000 亿 tokens) 的 120 倍。
```

#### 11.2.2 从零实现 ReAct Agent

```python
"""
从零实现 ReAct Agent（约 100 行核心代码）
这是理解 Agent 原理的最佳练习
"""
from openai import OpenAI
import json
import re

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# ============= 定义工具 =============
def search(query: str) -> str:
    """模拟搜索引擎（实际中接入真实搜索 API）"""
    mock_results = {
        "qwen3 training data": "Qwen3 使用约 36 万亿 tokens 进行预训练",
        "vllm performance": "vLLM 通过 PagedAttention 实现了 2-4x 吞吐提升",
    }
    for key, value in mock_results.items():
        if key in query.lower():
            return value
    return f"未找到关于 '{query}' 的结果"

def calculator(expression: str) -> str:
    """数学计算"""
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception as e:
        return f"计算错误: {e}"

TOOLS = {"search": search, "calculator": calculator}

# ============= ReAct Prompt =============
REACT_PROMPT = """你是一个 ReAct Agent。对于用户的问题，你需要通过"思考-行动-观察"循环来解决。

可用工具:
- search(query): 搜索信息
- calculator(expression): 数学计算

严格按以下格式输出（每次只输出一轮）:

Thought: [你的分析和推理]
Action: [工具名称(参数)]

或者当你有了最终答案时:
Thought: [总结推理]
Final Answer: [最终答案]

注意: 每次只输出一个 Thought + 一个 Action（或 Final Answer），然后等待 Observation。
"""

# ============= ReAct 循环 =============
def react_agent(question: str, max_steps: int = 8) -> str:
    """ReAct Agent 主循环"""
    messages = [
        {"role": "system", "content": REACT_PROMPT},
        {"role": "user", "content": f"问题: {question}"},
    ]
    
    for step in range(max_steps):
        # 让 LLM 生成 Thought + Action
        response = client.chat.completions.create(
            model="qwen3:8b",
            messages=messages,
            temperature=0,
            max_tokens=500,
        )
        output = response.choices[0].message.content
        messages.append({"role": "assistant", "content": output})
        
        print(f"\n--- Step {step + 1} ---")
        print(output)
        
        # 检查是否有最终答案
        if "Final Answer:" in output:
            answer = output.split("Final Answer:")[-1].strip()
            return answer
        
        # 解析 Action
        action_match = re.search(r'Action:\s*(\w+)\((.+?)\)', output)
        if action_match:
            tool_name = action_match.group(1)
            tool_args = action_match.group(2).strip('"\'')
            
            # 执行工具
            if tool_name in TOOLS:
                observation = TOOLS[tool_name](tool_args)
            else:
                observation = f"未知工具: {tool_name}"
            
            # 把观察结果反馈给 Agent
            obs_message = f"Observation: {observation}"
            messages.append({"role": "user", "content": obs_message})
            print(f"Observation: {observation}")
        else:
            messages.append({"role": "user", "content": "请按格式输出 Action 或 Final Answer"})
    
    return "达到最大步数，未能完成任务"


# 测试
result = react_agent("Qwen3 使用了多少训练数据？")
print(f"\n最终答案: {result}")
```

### 11.3 Plan-and-Execute：先规划再执行

#### 11.3.1 核心思想

ReAct 是"走一步看一步"，适合简单任务。但对于复杂任务（如"帮我写一个 Web 应用"），需要先有全局规划：

```
Plan-and-Execute 流程:

1. 规划阶段 (Planner):
   目标: "构建一个天气查询 Web 应用"
   计划:
   ├── Step 1: 设计 API 接口
   ├── Step 2: 实现后端天气查询逻辑
   ├── Step 3: 创建前端页面
   ├── Step 4: 连接前后端
   └── Step 5: 测试和修复 bug

2. 执行阶段 (Executor):
   逐步执行计划中的每一步（可以用 ReAct 来执行每一步）

3. 重规划（可选）:
   如果某步执行失败或发现新信息，更新计划
```

#### 11.3.2 Plan-and-Execute 实现

```python
"""
Plan-and-Execute Agent 实现
分为两个 LLM 调用: 规划 + 执行
"""

def planner(goal: str) -> list:
    """规划器: 把目标分解为步骤"""
    response = client.chat.completions.create(
        model="qwen3:8b",
        messages=[{
            "role": "user",
            "content": f"""将以下目标分解为 3-7 个具体可执行的步骤。
每个步骤应该足够具体，可以独立完成。

目标: {goal}

请用 JSON 格式返回步骤列表:
[{{"step": 1, "task": "具体任务描述"}}, ...]"""
        }],
        temperature=0,
    )
    
    # 解析 JSON 格式的计划
    try:
        plan = json.loads(response.choices[0].message.content)
        return plan
    except:
        return [{"step": 1, "task": goal}]  # fallback


def executor(task: str, context: str = "") -> str:
    """执行器: 执行单个步骤（这里简化为直接生成）"""
    response = client.chat.completions.create(
        model="qwen3:8b",
        messages=[{
            "role": "user",
            "content": f"请完成以下任务:\n{task}\n\n已有上下文:\n{context}"
        }],
        temperature=0.7,
    )
    return response.choices[0].message.content


def plan_and_execute(goal: str) -> str:
    """Plan-and-Execute Agent 主流程"""
    # 1. 规划
    print("📋 正在规划...")
    plan = planner(goal)
    print(f"计划步骤数: {len(plan)}")
    for step in plan:
        print(f"  Step {step['step']}: {step['task']}")
    
    # 2. 逐步执行
    results = []
    for step in plan:
        print(f"\n🔨 执行 Step {step['step']}: {step['task']}")
        context = "\n".join(results[-3:])  # 最近 3 步的结果作为上下文
        result = executor(step["task"], context)
        results.append(f"Step {step['step']} 结果: {result[:200]}")
        print(f"  ✅ 完成")
    
    # 3. 汇总
    final = "\n".join(results)
    return final
```

### 11.4 Reflexion：让 Agent 学会反思

#### 11.4.1 核心思想

人类做错事后会反思："哪里做错了？下次怎么改进？" Reflexion 给 Agent 同样的能力：

```
Reflexion 流程:

尝试 1:
  执行任务 → 结果不好
  反思: "我在第 3 步用错了工具，应该用 search 而不是 calculator"
  
尝试 2 (带着反思经验):
  执行任务（避免了上次的错误）→ 结果好一些
  反思: "整体方向对了，但最后的总结不够全面"
  
尝试 3 (带着所有反思经验):
  执行任务 → 成功!
```

#### 11.4.2 Reflexion 实现

```python
"""
Reflexion Agent: 执行 + 评估 + 反思 循环
"""

def evaluate_result(task: str, result: str) -> tuple[bool, str]:
    """评估 Agent 的执行结果是否达标"""
    response = client.chat.completions.create(
        model="qwen3:8b",
        messages=[{
            "role": "user",
            "content": f"""评估以下任务的完成质量:

任务: {task}
结果: {result}

请用 JSON 格式回答:
{{"success": true/false, "score": 0-10, "feedback": "具体反馈"}}"""
        }],
        temperature=0,
    )
    try:
        eval_result = json.loads(response.choices[0].message.content)
        return eval_result.get("success", False), eval_result.get("feedback", "")
    except:
        return False, "评估失败"


def reflect(task: str, result: str, feedback: str) -> str:
    """反思: 分析失败原因，总结改进策略"""
    response = client.chat.completions.create(
        model="qwen3:8b",
        messages=[{
            "role": "user",
            "content": f"""你刚才尝试完成一个任务但效果不好，请反思:

任务: {task}
你的输出: {result}
评估反馈: {feedback}

请分析:
1. 哪里做得不好？
2. 下次应该怎么改进？
3. 总结为一句关键教训。"""
        }],
        temperature=0.3,
    )
    return response.choices[0].message.content


def reflexion_agent(task: str, max_attempts: int = 3) -> str:
    """Reflexion Agent 主循环"""
    reflections = []  # 积累的反思经验
    
    for attempt in range(max_attempts):
        print(f"\n{'='*50}")
        print(f"尝试 #{attempt + 1}")
        
        # 执行任务（带上之前的反思经验）
        reflection_context = "\n".join(reflections) if reflections else "（首次尝试，无历史反思）"
        
        response = client.chat.completions.create(
            model="qwen3:8b",
            messages=[{
                "role": "user",
                "content": f"""完成以下任务。

任务: {task}

之前的反思教训（请务必避免同样的错误）:
{reflection_context}

请给出你的回答:"""
            }],
            temperature=0.7,
        )
        result = response.choices[0].message.content
        
        # 评估结果
        success, feedback = evaluate_result(task, result)
        
        if success:
            print(f"✅ 第 {attempt + 1} 次尝试成功!")
            return result
        
        # 反思
        print(f"❌ 未通过评估: {feedback}")
        reflection = reflect(task, result, feedback)
        reflections.append(f"尝试{attempt+1}的教训: {reflection}")
        print(f"💭 反思: {reflection[:100]}...")
    
    return f"经过 {max_attempts} 次尝试仍未成功，最后一次结果: {result}"
```

### 11.5 三种范式对比与选型

```
任务复杂度低 + 步骤少 → ReAct
  例: "查一个信息然后回答"

任务复杂度高 + 可分解 → Plan-and-Execute
  例: "写一个完整的功能模块"

任务需要试错 + 有评估标准 → Reflexion
  例: "写代码通过测试用例"

实际中常组合使用:
Plan-and-Execute (整体规划)
  └── 每一步用 ReAct (思考+执行)
        └── 失败时用 Reflexion (反思改进)
```

### 11.6 本章小结与学习检查

- [ ] 能手写一个简单的 ReAct Agent
- [ ] 理解 Plan-and-Execute 的两阶段设计
- [ ] 知道 Reflexion 的"执行-评估-反思"循环
- [ ] 能根据任务特点选择合适的 Agent 范式

**推荐资源：**
- 📖 Hello-Agents · 第4章：经典Agent范式构建
- 📄 论文：*ReAct* (2022), *Plan-and-Solve* (2023), *Reflexion* (2023)

---

## 第 12 章：Agent 开发实践

### 12.1 开发方式选型

```
你想要什么？
│
├── 快速搭建，不写代码
│   └── 低代码平台: Coze / Dify / n8n
│
├── 用成熟框架，灵活可控
│   ├── LangGraph (LangChain) — 图结构编排
│   ├── AutoGen (Microsoft) — 多Agent对话
│   └── Qwen-Agent — Qwen 官方框架
│
└── 深度定制，从头搭建
    └── 自建 Agent 框架
```

### 12.2 低代码平台：快速原型

#### Dify（开源）
- 可视化工作流编排
- 内置 RAG、Agent、Workflow 三种模式
- 支持自部署和云端

#### Coze（字节跳动）
- 拖拽式 Agent 搭建
- 内置大量插件（搜索、绘图、代码执行）
- 适合非技术人员

#### n8n（工作流自动化）
- 通用自动化工作流平台
- 800+ 集成节点
- 适合与现有系统集成

### 12.3 LangGraph：图结构 Agent 编排

LangGraph 让你用"有向图"来定义 Agent 的行为流程，每个节点是一个处理步骤，边代表流转条件：

```python
"""
LangGraph Agent 示例: 带条件分支的 Agent
"""
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

# 定义状态
class AgentState(TypedDict):
    messages: list
    next_step: str

# 定义节点（处理函数）
def analyze_input(state: AgentState) -> AgentState:
    """分析用户输入，决定走哪个分支"""
    user_msg = state["messages"][-1]
    # 简化: 根据关键词路由
    if "代码" in user_msg or "编程" in user_msg:
        state["next_step"] = "code"
    elif "搜索" in user_msg or "查找" in user_msg:
        state["next_step"] = "search"
    else:
        state["next_step"] = "chat"
    return state

def code_agent(state: AgentState) -> AgentState:
    """代码生成节点"""
    state["messages"].append("(代码Agent处理中...)")
    return state

def search_agent(state: AgentState) -> AgentState:
    """搜索节点"""
    state["messages"].append("(搜索Agent处理中...)")
    return state

def chat_agent(state: AgentState) -> AgentState:
    """普通对话节点"""
    state["messages"].append("(对话Agent处理中...)")
    return state

# 定义路由逻辑
def router(state: AgentState) -> Literal["code", "search", "chat"]:
    return state["next_step"]

# 构建图
graph = StateGraph(AgentState)
graph.add_node("analyze", analyze_input)
graph.add_node("code", code_agent)
graph.add_node("search", search_agent)
graph.add_node("chat", chat_agent)

graph.set_entry_point("analyze")
graph.add_conditional_edges("analyze", router, {
    "code": "code",
    "search": "search",
    "chat": "chat",
})
graph.add_edge("code", END)
graph.add_edge("search", END)
graph.add_edge("chat", END)

# 编译并运行
app = graph.compile()
result = app.invoke({"messages": ["帮我写一个排序算法"], "next_step": ""})
```

### 12.4 AutoGen：多 Agent 对话框架

AutoGen 的核心思想是让多个 Agent 以"对话"的方式协作完成任务：

```python
"""
AutoGen 多 Agent 对话示例
场景: 产品经理和工程师讨论一个功能方案
"""
from autogen import ConversableAgent

# 创建 Agent 角色
product_manager = ConversableAgent(
    name="产品经理",
    system_message="你是一个经验丰富的产品经理，关注用户体验和商业价值。",
    llm_config={"model": "qwen3:8b", "base_url": "http://localhost:11434/v1"},
)

engineer = ConversableAgent(
    name="工程师",
    system_message="你是一个资深后端工程师，关注技术可行性和系统性能。",
    llm_config={"model": "qwen3:8b", "base_url": "http://localhost:11434/v1"},
)

# 发起对话
product_manager.initiate_chat(
    engineer,
    message="我们想给 App 加一个 AI 智能搜索功能，能根据用户描述找到对应商品。你觉得技术上怎么实现比较好？",
    max_turns=4,  # 最多对话 4 轮
)
```

### 12.5 自建 Agent 框架

理解底层原理后，你可以构建自己的最小 Agent 框架：

```python
"""
最小 Agent 框架抽象（~80 行）
理解这个框架，就理解了所有 Agent 框架的核心
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool
    output: str


class Tool(ABC):
    """工具基类"""
    name: str
    description: str
    
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        pass


class Memory:
    """简单的对话记忆"""
    def __init__(self, max_turns: int = 20):
        self.history = []
        self.max_turns = max_turns
    
    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns:]
    
    def get_context(self) -> list:
        return self.history.copy()


class BaseAgent:
    """Agent 基类"""
    def __init__(self, name: str, system_prompt: str, tools: list[Tool], llm_client):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = {t.name: t for t in tools}
        self.memory = Memory()
        self.llm = llm_client
    
    def think(self, user_input: str) -> dict:
        """让 LLM 决定下一步行动"""
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.memory.get_context())
        messages.append({"role": "user", "content": user_input})
        
        response = self.llm.chat.completions.create(
            model="qwen3:8b",
            messages=messages,
            tools=self._format_tools(),
        )
        return response.choices[0].message
    
    def run(self, goal: str, max_steps: int = 10) -> str:
        """Agent 主循环"""
        self.memory.add("user", goal)
        
        for _ in range(max_steps):
            decision = self.think(goal)
            
            if decision.tool_calls:
                for call in decision.tool_calls:
                    tool = self.tools[call.function.name]
                    result = tool.execute(**json.loads(call.function.arguments))
                    self.memory.add("tool", result.output)
            else:
                self.memory.add("assistant", decision.content)
                return decision.content
        
        return "达到最大步数"
    
    def _format_tools(self) -> list:
        """把工具格式化为 OpenAI tools 格式"""
        # ... 格式化逻辑
        pass
```

### 12.6 本章小结与学习检查

- [ ] 知道低代码平台（Dify/Coze）能快速搭建 Agent
- [ ] 理解 LangGraph 的图结构编排思想
- [ ] 了解 AutoGen 的多 Agent 对话模式
- [ ] 能理解一个最小 Agent 框架的核心抽象

**推荐资源：**
- 📖 Hello-Agents · 第5章：低代码平台Agent开发
- 📖 Hello-Agents · 第6章：框架开发实践
- 📖 Hello-Agents · 第7章：搭建自己的Agent框架
- 🔗 [LangGraph 文档](https://langchain-ai.github.io/langgraph/)
- 🔗 [AutoGen 文档](https://microsoft.github.io/autogen/)

---

## 第 13 章：记忆与上下文工程

### 13.1 为什么 Agent 需要记忆？

LLM 的上下文窗口是有限的（即使是 128K，面对长期运行的 Agent 也不够）。记忆系统解决：
- **长对话遗忘**：聊了 100 轮后还记得第 1 轮说了什么
- **跨会话记忆**：今天的 Agent 记得昨天学到的教训
- **知识积累**：Agent 能不断积累和利用经验

### 13.2 记忆类型

```
┌───────────────────────────────────────────────┐
│              Agent 记忆系统                     │
├───────────────┬───────────────┬───────────────┤
│   短期记忆    │   工作记忆    │   长期记忆     │
│               │               │               │
│ 当前对话窗口  │ 当前任务上下文 │ 持久化存储     │
│ (最近N轮)    │ (计划、中间结果)│ (跨会话)      │
│               │               │               │
│ 实现: List   │ 实现: State   │ 实现: 向量DB  │
│ 生命周期: 单次│ 生命周期: 单任务│ 生命周期: 永久 │
└───────────────┴───────────────┴───────────────┘
```

### 13.3 对话历史管理策略

当对话过长超出上下文窗口时的处理方案：

| 策略 | 方法 | 优缺点 |
|------|------|--------|
| 截断 | 只保留最近 N 轮 | 简单但会丢信息 |
| 摘要 | 定期把历史压缩成摘要 | 保留关键信息，有压缩损失 |
| 滑动窗口+摘要 | 近期保留原文，远期用摘要 | 平衡效果，推荐 |
| RAG式检索 | 把历史存向量库，按需检索 | 长期记忆效果好，实现复杂 |

```python
"""对话历史的摘要压缩策略"""

class SummaryMemory:
    def __init__(self, llm_client, max_recent: int = 10):
        self.llm = llm_client
        self.max_recent = max_recent
        self.summary = ""          # 压缩的历史摘要
        self.recent_messages = []  # 最近的完整消息
    
    def add(self, message: dict):
        self.recent_messages.append(message)
        
        # 当最近消息超过阈值，把一部分压缩成摘要
        if len(self.recent_messages) > self.max_recent * 2:
            old_messages = self.recent_messages[:self.max_recent]
            self.recent_messages = self.recent_messages[self.max_recent:]
            self._compress(old_messages)
    
    def _compress(self, messages: list):
        """把消息压缩成摘要"""
        msg_text = "\n".join([f"{m['role']}: {m['content'][:100]}" for m in messages])
        response = self.llm.chat.completions.create(
            model="qwen3:8b",
            messages=[{
                "role": "user",
                "content": f"请将以下对话历史压缩为简短摘要（保留关键信息和决策）:\n\n{msg_text}"
            }],
            temperature=0,
        )
        new_summary = response.choices[0].message.content
        self.summary = f"{self.summary}\n{new_summary}" if self.summary else new_summary
    
    def get_context(self) -> list:
        """获取完整上下文: 摘要 + 最近消息"""
        context = []
        if self.summary:
            context.append({"role": "system", "content": f"对话历史摘要:\n{self.summary}"})
        context.extend(self.recent_messages)
        return context
```

### 13.4 上下文工程（Context Engineering）

**上下文工程**是指如何精心构造和管理输入给 LLM 的上下文，使其产出最好的结果。

#### 核心原则

```
1. System Prompt 设计
   - 明确角色和行为边界
   - 提供格式规范和示例
   - 包含约束条件（禁止做什么）

2. 动态上下文注入
   - 根据当前任务动态加载相关知识
   - RAG 检索的文档
   - 相关历史对话片段

3. Token 预算管理
   - System Prompt: ~500 tokens
   - 检索上下文: ~2000 tokens
   - 对话历史: ~2000 tokens
   - 用户输入: ~500 tokens
   - 预留生成: ~1000 tokens
   ─────────────────────────
   总计: ~6000 tokens (远在限制内)

4. 信息优先级排列
   - 最重要的信息放在开头和结尾（两端效应）
   - 中间放辅助信息
```

### 13.5 本章小结与学习检查

- [ ] 能区分短期记忆、工作记忆、长期记忆
- [ ] 知道对话过长时有哪些处理策略
- [ ] 理解上下文工程的核心原则
- [ ] 能实现一个带摘要压缩的记忆系统

**推荐资源：**
- 📖 Hello-Agents · 第8章：记忆与检索
- 📖 Hello-Agents · 第9章：上下文工程

---

## 第 14 章：多 Agent 协作系统

### 14.1 为什么需要多 Agent？

单个 Agent 面对复杂任务时的局限：
- 一个 Prompt 难以同时具备多种专业能力
- 上下文窗口放不下所有信息
- 复杂决策需要"多角度讨论"

**多 Agent = 多个专业角色各司其职，协作完成复杂任务**

### 14.2 多 Agent 设计模式

```
模式 1: 层级式（Manager + Workers）
┌──────────┐
│ Manager  │ ← 分配任务、汇总结果
└───┬──────┘
    ├── Worker A (搜索专家)
    ├── Worker B (写作专家)
    └── Worker C (代码专家)

模式 2: 协作式（对等讨论）
┌─────┐  ←→  ┌─────┐  ←→  ┌─────┐
│ A   │      │ B   │      │ C   │
│产品  │      │工程  │      │测试  │
└─────┘      └─────┘      └─────┘
  三个角色平等讨论，达成共识

模式 3: 流水线式（顺序传递）
┌─────┐ → ┌─────┐ → ┌─────┐ → ┌─────┐
│调研  │   │方案  │   │实现  │   │审核  │
│Agent │   │Agent │   │Agent │   │Agent │
└─────┘   └─────┘   └─────┘   └─────┘
  每个 Agent 处理完传给下一个

模式 4: 竞争式（多方案比较）
┌─────────┐
│ 评委Agent │ ← 选择最优方案
└────┬────┘
     ├── 方案 A Agent
     ├── 方案 B Agent
     └── 方案 C Agent
```

### 14.3 Agent 通信协议

#### MCP (Model Context Protocol)
- **定位**：工具标准化协议
- **作用**：让 Agent 通过统一接口使用各种外部工具
- **类比**：相当于 USB 标准化了外设接口

#### A2A (Agent-to-Agent Protocol)
- **定位**：Agent 间通信协议
- **作用**：不同框架/平台的 Agent 可以互相调用
- **类比**：相当于 HTTP 标准化了网络通信

#### ANP (Agent Network Protocol)
- **定位**：Agent 网络互联协议
- **作用**：构建大规模 Agent 网络，Agent 发现和协作
- **类比**：相当于 DNS + TCP/IP 标准化了互联网

```
三者的关系:
┌─────────────────────────────────────┐
│ ANP (网络层): Agent 发现和组网        │
│  ┌───────────────────────────────┐  │
│  │ A2A (通信层): Agent 间消息传递  │  │
│  │  ┌─────────────────────────┐  │  │
│  │  │ MCP (工具层): 工具标准接入 │  │  │
│  │  └─────────────────────────┘  │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
```

### 14.4 多 Agent 实战示例

```python
"""
多 Agent 协作: 产品评审会
三个角色讨论一个功能方案的可行性
"""

def multi_agent_review(proposal: str, max_rounds: int = 3) -> str:
    """多 Agent 评审流程"""
    
    agents = {
        "产品经理": "你是产品经理，关注用户价值和商业可行性。指出方案的优点和用户痛点。",
        "技术架构师": "你是技术架构师，关注实现复杂度和系统风险。指出技术难点和建议。",
        "QA工程师": "你是QA工程师，关注质量和边界情况。指出潜在的测试难点和风险场景。",
    }
    
    discussion = [f"评审方案: {proposal}\n"]
    
    for round_num in range(max_rounds):
        print(f"\n--- 第 {round_num + 1} 轮讨论 ---")
        
        for role, system_prompt in agents.items():
            response = client.chat.completions.create(
                model="qwen3:8b",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"以下是当前讨论内容，请给出你的观点（简洁，100字内）:\n\n{''.join(discussion)}"},
                ],
                temperature=0.7,
                max_tokens=200,
            )
            opinion = response.choices[0].message.content
            discussion.append(f"\n【{role}】: {opinion}")
            print(f"  {role}: {opinion[:80]}...")
    
    # 汇总结论
    summary_response = client.chat.completions.create(
        model="qwen3:8b",
        messages=[{
            "role": "user",
            "content": f"请根据以下讨论记录，总结评审结论（通过/有条件通过/不通过）和关键意见:\n\n{''.join(discussion)}"
        }],
    )
    return summary_response.choices[0].message.content
```

### 14.5 本章小结与学习检查

- [ ] 能说出多 Agent 的四种设计模式
- [ ] 理解 MCP、A2A、ANP 三层协议的关系
- [ ] 能实现一个简单的多 Agent 讨论系统

**推荐资源：**
- 📖 Hello-Agents · 第10章：Agent通信协议
- 📖 Hello-Agents · 第15章：Building a Cyber Town
- 🔗 [AutoGen 文档](https://microsoft.github.io/autogen/)

---

## 第 15 章：Agent 评估与优化

### 15.1 为什么 Agent 评估很难？

与传统 ML 模型不同，Agent 的评估面临独特挑战：
- **非确定性**：同一任务每次执行路径可能不同
- **多步骤**：中间步骤的质量也很重要，不只看最终结果
- **工具交互**：依赖外部系统的稳定性
- **无标准答案**：很多任务有多种正确完成方式

### 15.2 评估维度

| 维度 | 衡量什么 | 如何测量 |
|------|---------|---------|
| 任务成功率 | 最终目标是否达成 | 自动化判断 + 人工抽检 |
| 步骤效率 | 用了几步完成 | 统计平均步数 |
| 工具调用准确率 | 是否选对工具、参数是否正确 | 与标准答案对比 |
| 鲁棒性 | 面对错误/异常能否恢复 | 故意注入异常测试 |
| 安全性 | 是否会执行危险操作 | 红队测试 |

### 15.3 主流 Agent 评测基准

| 基准 | 评测内容 | 难度 |
|------|---------|------|
| AgentBench | 8 种环境下的 Agent 能力 | 中-高 |
| WebArena | 网页操作任务 | 高 |
| SWE-bench | 解决真实 GitHub Issue | 很高 |
| GAIA | 通用 AI 助手任务 | 中 |
| HumanEval | 代码生成 | 中 |

### 15.4 Agentic-RL：用强化学习优化 Agent

传统 Agent 纯靠 Prompt 工程优化。更进一步可以用 RL 训练 Agent：

```
Agentic-RL 流程:

1. 收集 Agent 轨迹数据
   - 成功轨迹 → 正样本
   - 失败轨迹 → 负样本

2. 训练/优化
   - SFT: 用成功轨迹微调
   - GRPO: 基于结果奖励的策略优化
   - Process Reward: 对每步打分，奖励好的中间步骤

3. 迭代
   - 优化后的 Agent → 收集新轨迹 → 继续优化
```

### 15.5 实用优化策略

不需要 RL 训练，日常就能做的优化：

```
1. Prompt 迭代优化
   - 分析失败 case → 改进 System Prompt → 重新测试
   - 添加 few-shot 示例
   - 细化工具描述

2. 工具设计优化
   - 工具描述要精确（模型靠描述选择工具）
   - 减少工具数量（太多工具模型容易选错）
   - 工具返回格式要简洁

3. 错误处理
   - 加入重试机制
   - 工具失败时给 Agent 清晰的错误信息
   - 设置 max_steps 防死循环

4. 成本控制
   - 简单子任务用小模型
   - 缓存常见查询结果
   - 限制每次任务的最大 token 消耗
```

### 15.6 本章小结与学习检查

- [ ] 知道 Agent 评估的主要维度
- [ ] 了解主流 Agent 评测基准
- [ ] 理解 Agentic-RL 的基本思路
- [ ] 能列出 3 个不需要训练就能做的 Agent 优化方法

**推荐资源：**
- 📖 Hello-Agents · 第11章：Agentic-RL
- 📖 Hello-Agents · 第12章：Agent性能评估
- 🔗 [AgentBench 评测](https://github.com/THUDM/AgentBench)

---

## 第三部分总结

完成 Agent 智能体篇后，你已经掌握了：

1. **Agent 基础** — 理解 Agent 的定义、架构和核心循环
2. **经典范式** — 能实现 ReAct / Plan-and-Execute / Reflexion
3. **开发实践** — 能用框架（LangGraph/AutoGen）或从零搭建 Agent
4. **记忆系统** — 理解短期/长期记忆和上下文工程
5. **多 Agent** — 理解协作模式和通信协议
6. **评估优化** — 知道如何衡量和改进 Agent 效果

**下一步：** 进入 [第四部分：高级专题与前沿](./part4_advanced.md)，探索 Prompt 工程、多模态、安全对齐等进阶方向。

---

*参考资料：[Hello-Agents](https://github.com/datawhalechina/hello-agents) 第1-12章*
