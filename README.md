<p align="center">
  <h1 align="center">LLM Learning Roadmap</h1>
  <h3 align="center">大模型学习路线指南</h3>
  <p align="center">一个月从零开始，系统掌握大模型理论、工程实践与 Agent 应用开发</p>
</p>


<p align="center">
  <img src="https://img.shields.io/badge/Transformer-核心架构-informational?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTV6TTIgMTdsOCAxMCA1LTEwLTV6Ii8+PC9zdmc+" alt="Transformer">
  <img src="https://img.shields.io/badge/RAG-检索增强-success" alt="RAG">
  <img src="https://img.shields.io/badge/Agent-智能体-blueviolet" alt="Agent">
  <img src="https://img.shields.io/badge/LoRA-微调-ff69b4" alt="LoRA">
  <img src="https://img.shields.io/badge/MCP-协议-critical" alt="MCP">
  <img src="https://img.shields.io/badge/vLLM-部署-9cf" alt="vLLM">
</p>

---

## Overview

本项目是一份面向**有编程基础但零 AI 经验**的程序员的大模型系统化学习路线。覆盖从底层数学原理到上层 Agent 应用的完整知识链路，每章配有通俗讲解、代码示例和学习检查清单。

### Features

- **零基础友好** — 大量生活化比喻 + 逐行注释代码，确保能看懂
- **全栈覆盖** — 理论 → 工程 → Agent → 前沿，一条路线打通
- **代码驱动** — 每个知识点都有可运行的 Python 代码示例
- **模块化结构** — 5 个独立文档，按需阅读，互不依赖
- **持续更新** — 跟进大模型领域最新技术和最佳实践

---

## Tech Stack

<table>
<tr>
<td align="center"><b>模型</b></td>
<td>
  <img src="https://img.shields.io/badge/Qwen3-通义千问-blue?logo=alibabacloud" alt="Qwen3">
  <img src="https://img.shields.io/badge/LLaMA-Meta-purple?logo=meta" alt="LLaMA">
  <img src="https://img.shields.io/badge/DeepSeek-幻方-green" alt="DeepSeek">
</td>
</tr>
<tr>
<td align="center"><b>部署</b></td>
<td>
  <img src="https://img.shields.io/badge/vLLM-生产部署-orange" alt="vLLM">
  <img src="https://img.shields.io/badge/Ollama-本地运行-black?logo=ollama" alt="Ollama">
  <img src="https://img.shields.io/badge/SGLang-结构化生成-yellow" alt="SGLang">
</td>
</tr>
<tr>
<td align="center"><b>框架</b></td>
<td>
  <img src="https://img.shields.io/badge/LangChain-应用框架-darkgreen?logo=langchain" alt="LangChain">
  <img src="https://img.shields.io/badge/LangGraph-Agent编排-teal" alt="LangGraph">
  <img src="https://img.shields.io/badge/AutoGen-多Agent-blue?logo=microsoft" alt="AutoGen">
  <img src="https://img.shields.io/badge/HuggingFace-模型生态-yellow?logo=huggingface" alt="HuggingFace">
</td>
</tr>
<tr>
<td align="center"><b>工具</b></td>
<td>
  <img src="https://img.shields.io/badge/PyTorch-深度学习-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ChromaDB-向量数据库-darkred" alt="ChromaDB">
  <img src="https://img.shields.io/badge/PEFT-高效微调-pink" alt="PEFT">
  <img src="https://img.shields.io/badge/MCP-工具协议-lightblue" alt="MCP">
</td>
</tr>
</table>

---

## Roadmap

```
                         大模型全栈学习路线（1 个月）

 ┌─────────┐   ┌─────────┐   ┌──────────┐   ┌──────────┐
 │  第1周  │──▶│  第2周  │──▶│  第3周   │──▶│  第4周   │
 │基础理论 │   │工程开发 │   │Agent开发 │   │高级专题  │
 └─────────┘   └─────────┘   └──────────┘   └──────────┘
      │              │              │              │
      ▼              ▼              ▼              ▼
 Transformer     部署框架      Agent范式      Prompt工程
  训练范式       微调实战      多Agent协作     多模态
  推理优化       RAG系统      记忆与上下文    安全与对齐
                 工具调用      评估与优化      成本优化
```

---

## Table of Contents

### 📘 [Part 1：基础理论篇](./part1_theory.md)　`第 1 周`

> 理解"模型是怎么炼成的"

| 章节 | 主题 | 关键词 |
|:----:|------|--------|
| Ch.1 | 大模型时代概览 | `发展历程` `模型家族` `Hello World` |
| Ch.2 | Transformer 架构核心 | `Self-Attention` `Multi-Head` `因果掩码` |
| Ch.3 | 大模型关键技术 | `RoPE` `GQA` `MoE` `SwiGLU` `RMSNorm` |
| Ch.4 | 训练范式全解 | `预训练` `SFT` `RLHF` `DPO` `Scaling Law` |
| Ch.5 | 推理优化技术 | `KV-Cache` `Flash Attention` `量化` `投机解码` |

### 📗 [Part 2：工程开发篇](./part2_engineering.md)　`第 2 周`

> 掌握"模型怎么用起来"

| 章节 | 主题 | 关键词 |
|:----:|------|--------|
| Ch.6 | 模型部署框架 | `vLLM` `SGLang` `Ollama` `PagedAttention` |
| Ch.7 | 微调实战 | `LoRA` `QLoRA` `全参微调` `数据构造` |
| Ch.8 | RAG 系统 | `Embedding` `向量数据库` `Reranker` `混合检索` |
| Ch.9 | Function Calling | `工具注册` `JSON Schema` `MCP协议` |

### 📙 [Part 3：Agent 智能体篇](./part3_agent.md)　`第 3 周`

> 掌握"让 AI 自主完成任务"

| 章节 | 主题 | 关键词 |
|:----:|------|--------|
| Ch.10 | Agent 基础 | `定义` `核心循环` `Agent vs Chatbot` |
| Ch.11 | 经典范式 | `ReAct` `Plan-and-Execute` `Reflexion` |
| Ch.12 | 开发实践 | `Dify` `LangGraph` `AutoGen` `自建框架` |
| Ch.13 | 记忆与上下文 | `Memory系统` `摘要压缩` `Context Engineering` |
| Ch.14 | 多 Agent 协作 | `设计模式` `MCP` `A2A` `ANP` |
| Ch.15 | 评估与优化 | `AgentBench` `Agentic-RL` `GRPO` |

### 📕 [Part 4：高级专题与前沿](./part4_advanced.md)　`第 4 周`

> 保持技术敏感度，跟进前沿

| 章节 | 主题 | 关键词 |
|:----:|------|--------|
| Ch.16 | Prompt 工程 | `CoT` `ToT` `CRAFT框架` `注入防御` |
| Ch.17 | 多模态大模型 | `VLM` `Qwen-VL` `图文理解` `多模态Agent` |
| Ch.18 | 安全与对齐 | `幻觉` `Guardrails` `Red Teaming` |
| Ch.19 | 成本优化 | `Prompt缓存` `模型级联` `Token预算` |
| Ch.20 | Browser Agent | `网页操作` `屏幕理解` `WebArena` |

### 📎 [附录：资源与参考](./appendix.md)

> 必读论文 · 推荐课程 · 踩坑速查 · 实战项目索引

---

## Quick Start

```bash
# 克隆本项目
git clone https://github.com/your-username/llm-learnning-roadmap.git
cd llm-learnning-roadmap

# 按顺序阅读（推荐）
# 1. 先看 README 了解全貌
# 2. 从 part1_theory.md 开始逐步学习
# 3. 每章都有代码示例，建议边读边跑
```

**快速体验大模型（5分钟）：**

```bash
# 安装 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 运行 Qwen3-8B
ollama run qwen3:8b

# 开始对话
>>> 用一句话解释什么是 Transformer
```

---

## Who Is This For

| 你的背景 | 建议路径 | 预计时间 |
|----------|----------|----------|
| 零 AI 基础的程序员 | Part 1 → 2 → 3 → 4（按顺序） | 4 周 |
| 有深度学习基础 | 快速浏览 Part 1 → 重点 Part 2 & 3 | 2-3 周 |
| 已有大模型使用经验 | 直接从 Part 3 Agent 篇开始 | 1-2 周 |
| 只想做 Agent 应用 | Part 3 + 附录实战项目参考 | 1 周 |

---

## References

| 资料 | 说明 |
|------|------|
| [Hello-Agents (Datawhale)](https://github.com/datawhalechina/hello-agents) | 开源 Agent 系统化教程，5 部分 16 章 |
| [Qwen 官方文档](https://qwen.readthedocs.io/) | Qwen 系列模型部署、微调、API 指南 |
| [HuggingFace NLP Course](https://huggingface.co/learn/nlp-course) | Transformers 库从入门到实战 |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | 一站式大模型微调框架 |
| [LangChain Docs](https://python.langchain.com/) | RAG / Agent 应用开发框架 |
| [vLLM Docs](https://docs.vllm.ai/) | 高性能推理部署引擎 |

---

## Contributing

欢迎贡献！如果你发现错误、有补充建议或想添加新内容：

1. Fork 本仓库
2. 创建你的分支 (`git checkout -b feature/amazing-addition`)
3. 提交修改 (`git commit -m 'Add: 新增xxx内容'`)
4. Push 到分支 (`git push origin feature/amazing-addition`)
5. 发起 Pull Request

---

## Star History

如果这份指南对你有帮助，请给个 Star 支持一下！

---

## License

<img src="https://img.shields.io/badge/license-CC_BY--SA_4.0-blue" alt="License">

本项目采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 协议。你可以自由分享和改编，但需注明出处并以相同协议分发。

---

<p align="center">
  <b>学习原则</b><br><br>
  <img src="https://img.shields.io/badge/1-动手为王-blue?style=flat-square" alt="1">
  看 10 遍不如写 1 遍<br>
  <img src="https://img.shields.io/badge/2-理解原理-green?style=flat-square" alt="2">
  不要只会调 API<br>
  <img src="https://img.shields.io/badge/3-项目驱动-orange?style=flat-square" alt="3">
  学完就做小项目<br>
  <img src="https://img.shields.io/badge/4-持续跟进-red?style=flat-square" alt="4">
  关注开源社区动态
</p>

---

<p align="center">
  Made with ❤️ for the AI learning community
</p>
