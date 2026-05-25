# 附录：资源与参考

---

## 附录 A：必读论文清单

### 架构基础（必读）

| 论文 | 年份 | 核心贡献 | 阅读建议 |
|------|------|---------|---------|
| Attention Is All You Need | 2017 | 提出 Transformer 架构 | **必须精读**，反复看3遍 |
| BERT: Pre-training of Deep Bidirectional Transformers | 2018 | 预训练+微调范式 | 了解即可，Decoder-only 更主流 |
| Language Models are Few-Shot Learners (GPT-3) | 2020 | In-Context Learning，证明规模涌现 | 精读结论部分 |

### 训练与对齐

| 论文 | 年份 | 核心贡献 | 阅读建议 |
|------|------|---------|---------|
| Scaling Laws for Neural Language Models | 2020 | 模型/数据/算力的最优比例 | 理解核心结论 |
| Training Compute-Optimal LLMs (Chinchilla) | 2022 | 修正 Scaling Law，中等模型+更多数据 | 结合 Scaling Law 一起读 |
| Training Language Models to Follow Instructions (InstructGPT) | 2022 | 提出 RLHF 对齐方法 | 理解三步走流程 |
| Direct Preference Optimization (DPO) | 2023 | 简化对齐，无需奖励模型 | 精读数学推导 |

### 关键技术

| 论文 | 年份 | 核心贡献 | 阅读建议 |
|------|------|---------|---------|
| RoFormer: Enhanced Transformer with Rotary Position Embedding | 2021 | RoPE 旋转位置编码 | 重点看数学推导 |
| LoRA: Low-Rank Adaptation of Large Language Models | 2021 | 高效微调方法 | 必读，微调必备知识 |
| FlashAttention: Fast and Memory-Efficient Exact Attention | 2022 | IO-aware 注意力优化 | 理解核心思想 |
| GQA: Training Generalized Multi-Query Transformer Models | 2023 | 分组查询注意力 | 简短，快速精读 |

### Agent 领域

| 论文 | 年份 | 核心贡献 | 阅读建议 |
|------|------|---------|---------|
| Chain-of-Thought Prompting | 2022 | CoT 推理，Agent 的思维基础 | 必读 |
| ReAct: Synergizing Reasoning and Acting | 2022 | Agent 范式起源 | **必须精读** |
| Reflexion: Language Agents with Verbal Reinforcement Learning | 2023 | Agent 自我反思 | 理解循环机制 |
| Toolformer: Language Models Can Teach Themselves to Use Tools | 2023 | 模型自主学习使用工具 | 了解思想 |
| A Survey on Large Language Model based Autonomous Agents | 2023 | Agent 领域综述 | 作为索引参考 |

### Qwen 系列

| 论文 | 年份 | 核心贡献 |
|------|------|---------|
| Qwen Technical Report | 2023 | Qwen1 架构与训练细节 |
| Qwen2 Technical Report | 2024 | Qwen2 改进与评测 |
| Qwen2.5 Technical Report | 2024 | 更大规模训练与能力提升 |
| Qwen3 Technical Report | 2025 | MoE + Thinking Mode + 多模态 |

---

## 附录 B：推荐学习资源

### 在线课程

| 课程 | 平台 | 内容 | 适合阶段 |
|------|------|------|---------|
| Deep Learning Specialization | Coursera (吴恩达) | 深度学习基础完整体系 | 理论入门 |
| Generative AI for Everyone | Coursera (吴恩达) | AI 应用概念入门 | 零基础 |
| 生成式AI导论 | YouTube (李宏毅) | 中文讲解，通俗易懂 | 理论入门 |
| Stanford CS324: LLMs | Stanford | 大模型专题课 | 进阶 |
| DeepLearning.AI 短课程 | DeepLearning.AI | LangChain/RAG/Agent 等 | 工程实践 |
| 动手学深度学习 | d2l.ai | 代码驱动的深度学习 | 理论+代码 |

### 开源教程

| 项目 | 地址 | 内容 |
|------|------|------|
| **Hello-Agents (Datawhale)** | https://github.com/datawhalechina/hello-agents | Agent 系统学习（本指南核心参考） |
| LLM-CookBook (Datawhale) | https://github.com/datawhalechina/llm-cookbook | 大模型应用开发入门 |
| HuggingFace NLP Course | https://huggingface.co/learn/nlp-course | Transformers 库实战 |
| LLaMA-Factory | https://github.com/hiyouga/LLaMA-Factory | 一站式模型微调 |
| RAGFlow | https://github.com/infiniflow/ragflow | 企业级 RAG 引擎 |

### 书籍

| 书名 | 作者 | 适合人群 |
|------|------|---------|
| Build a Large Language Model (From Scratch) | Sebastian Raschka | 想从底层理解 LLM 的开发者 |
| 大规模语言模型：从理论到实践 | 张奇等 | 中文系统参考 |
| 动手学深度学习 | 李沐等 | 深度学习基础，代码驱动 |
| Designing Machine Learning Systems | Chip Huyen | ML 系统工程实践 |

### 社区与平台

| 社区 | 地址 | 用途 |
|------|------|------|
| HuggingFace | https://huggingface.co | 模型/数据集/在线Demo |
| 魔搭 ModelScope | https://modelscope.cn | 国内模型社区 |
| LMSYS Chatbot Arena | https://chat.lmsys.org | 模型能力排行榜 |
| OpenCompass | https://opencompass.org.cn | 大模型评测平台 |
| r/LocalLLaMA | Reddit | 本地大模型社区 |
| Qwen GitHub | https://github.com/QwenLM | Qwen 全系列代码 |

### 工具链速查

| 用途 | 推荐工具 |
|------|---------|
| 本地运行模型 | Ollama |
| 生产部署 | vLLM / SGLang |
| 模型微调 | LLaMA-Factory / HuggingFace TRL |
| RAG 框架 | LangChain / LlamaIndex |
| Agent 框架 | LangGraph / AutoGen / CrewAI |
| 向量数据库 | ChromaDB（开发）/ Milvus（生产） |
| Embedding 模型 | BGE-M3 / text-embedding-3 |
| Reranker | BGE-Reranker / Cohere Rerank |
| 低代码搭建 | Dify / Coze |

---

## 附录 C：常见问题与踩坑速查

### 环境与安装

| 问题 | 解决方案 |
|------|---------|
| CUDA 版本不兼容 | `nvidia-smi` 查看驱动版本，PyTorch 选对应 CUDA 版本安装 |
| pip install 很慢 | 使用清华镜像: `pip install -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| HuggingFace 下载慢 | 设置镜像: `export HF_ENDPOINT=https://hf-mirror.com` |
| 找不到 CUDA | 检查 `torch.cuda.is_available()`，确认 GPU 驱动安装正确 |

### 模型运行

| 问题 | 解决方案 |
|------|---------|
| OOM（显存不足） | ① 4bit 量化 ② gradient_checkpointing ③ 减小 batch_size ④ 换更小模型 |
| 推理结果重复 | 调高 repetition_penalty (1.05-1.2) 或 frequency_penalty |
| 输出乱码 | 检查 tokenizer 是否匹配模型；OpenAI 兼容接口用 `ensure_ascii=False` |
| 长文本被截断 | 检查 `max_model_len` 设置；确认模型支持的最大上下文 |
| vLLM 启动慢 | 首次编译 CUDA kernel 正常，后续使用缓存加速 |
| Ollama 运行卡顿 | 检查内存是否足够（模型大小×1.2）；确认未被其他进程占用 |

### 训练与微调

| 问题 | 解决方案 |
|------|---------|
| Loss 不下降 | ① LR 太大→减小 ② warmup 太短→加长 ③ 数据格式错误→检查 |
| Loss 突然飙升 | 可能遇到异常数据批次，加 gradient clipping |
| 微调后效果变差 | ① 数据质量差 ② 过拟合（减少 epoch）③ LR 太大破坏原有能力 |
| LoRA 合并后精度下降 | 正常现象，合并时建议用 FP32 精度 |

### RAG 系统

| 问题 | 解决方案 |
|------|---------|
| 召回不准 | ① 换更好的 Embedding (BGE-M3) ② 加 Reranker ③ 改进切分策略 |
| 回答不基于文档 | System Prompt 强调"只根据参考资料回答" + temperature=0 |
| 文档切分断句 | 用递归切分 + overlap；确保 separators 列表合理 |
| 检索太慢 | ① 加索引 (HNSW/IVF) ② 减少候选文档数 ③ 预过滤 |

### Agent 开发

| 问题 | 解决方案 |
|------|---------|
| Agent 陷入死循环 | 加 max_steps 限制；改进 stop condition |
| Function Calling 报错 | 检查 tools 定义的 JSON Schema 是否合法；temperature=0 |
| 工具选择错误 | 优化工具 description；减少工具数量；加 few-shot 示例 |
| 多 Agent 通信混乱 | 明确角色定义；规范消息格式；加 Orchestrator 角色 |
| Agent 执行太慢 | ① 并行化独立步骤 ② 用小模型做简单判断 ③ 缓存中间结果 |

---

## 附录 D：Hello-Agents 实战项目参考

以下是 [Hello-Agents](https://github.com/datawhalechina/hello-agents) 教程中的实战项目，可作为学完本指南后的进阶练习：

### 项目 1：智能旅行助手（第 13 章）

| 项目信息 | 详情 |
|---------|------|
| 核心技术 | MCP 协议 + 多 Agent 协作 |
| 学习目标 | 掌握 MCP 工具标准化接入，实现多 Agent 任务分工 |
| 难度 | ⭐⭐⭐⭐ |
| 前置知识 | 本指南第9章(Function Calling) + 第14章(多Agent) |
| 项目产出 | 能查航班、酒店、景点并生成行程规划的 Agent 系统 |

### 项目 2：自动化深度研究 Agent（第 14 章）

| 项目信息 | 详情 |
|---------|------|
| 核心技术 | Plan-and-Execute + 网络搜索 + 长文档处理 |
| 学习目标 | 实现类似 Deep Research 的自动研究系统 |
| 难度 | ⭐⭐⭐⭐⭐ |
| 前置知识 | 本指南第11章(Agent范式) + 第13章(记忆) |
| 项目产出 | 输入研究主题 → 自动搜索/阅读/总结 → 输出研究报告 |

### 项目 3：Building a Cyber Town（第 15 章）

| 项目信息 | 详情 |
|---------|------|
| 核心技术 | 多 Agent 社会模拟 + 记忆系统 + Agent 交互 |
| 学习目标 | 理解 Agent 社会化行为和涌现现象 |
| 难度 | ⭐⭐⭐⭐⭐ |
| 前置知识 | 本指南第14章(多Agent) + 第13章(记忆) |
| 项目产出 | 模拟小镇中多个 Agent 居民的日常生活和社交互动 |

### 项目 4：毕业设计 — 完整多 Agent 应用（第 16 章）

| 项目信息 | 详情 |
|---------|------|
| 核心技术 | 综合全部所学 |
| 学习目标 | 独立设计和实现一个完整的多 Agent 应用 |
| 难度 | ⭐⭐⭐⭐⭐ |
| 前置知识 | 本指南全部内容 |
| 项目产出 | 自选主题的端到端 Agent 系统 |

### 来自 Qwen3 全栈指南的 Demo 项目

| 项目 | 核心技术 | 学习重点 |
|------|---------|---------|
| 智能客服系统 | RAG + Function Calling + 意图路由 | 工程实践、系统架构 |
| 代码助手 | 代码生成 + 沙箱执行 + 自动修复 | 安全性、错误处理 |
| 数据分析 Agent | NL2SQL + Pandas + 图表生成 | 结构化输出、多步推理 |
| 长文档问答 | Long Context + Map-Reduce | 长上下文策略 |
| 多模态应用 | Qwen3-VL 图文理解 | 多模态处理 |
| 垂域知识库 | LoRA微调 + RAG + Agent | 端到端垂域方案 |

---

## 附录 E：学习里程碑检查表

### 第一阶段：理论入门（0-1 个月）

- [ ] 能解释 Self-Attention 的计算过程
- [ ] 理解预训练 → SFT → RLHF 完整流程
- [ ] 知道 RoPE、GQA、MoE 分别解决什么问题
- [ ] 在本地跑通一个开源大模型（Ollama + Qwen3-8B）
- [ ] 读完 *Attention Is All You Need* 论文
- [ ] 能估算一个模型需要多少显存

### 第二阶段：工程实践（1-3 个月）

- [ ] 用 vLLM 部署过模型服务
- [ ] 完成过一次 LoRA 微调（即使只是跑通流程）
- [ ] 搭建过一个可运行的 RAG 系统
- [ ] 实现过 Function Calling（至少2个工具）
- [ ] 能用 Python + OpenAI SDK 调用各种模型

### 第三阶段：Agent 开发（2-4 个月）

- [ ] 手写过一个 ReAct Agent（不用框架）
- [ ] 用过至少一个 Agent 框架（LangGraph / AutoGen）
- [ ] 实现过多 Agent 协作场景
- [ ] 了解 MCP 协议并尝试使用
- [ ] 给 Agent 添加过记忆系统

### 第四阶段：综合应用（3-6 个月）

- [ ] 完成至少一个端到端实战项目
- [ ] 实践过成本优化（缓存/模型级联/输出控制）
- [ ] 做过 Agent 效果评估与 Prompt 迭代优化
- [ ] 接触过多模态或 Browser Agent

### 长期目标

- [ ] 跟进开源社区最新动态（Qwen / vLLM / LangChain / AutoGen）
- [ ] 精读 3+ 篇核心论文并能向他人讲解
- [ ] 贡献过开源项目或分享过技术博客
- [ ] 独立设计和落地过一个生产级 AI 应用

---

## 结语

大模型领域的发展速度超出了所有人的想象。但越是变化快，越要打牢基础：

- **Transformer、Attention、Scaling Law** 这些核心原理不会过时
- **部署、微调、RAG** 这些工程能力是把模型能力转化为产品价值的关键
- **Agent 范式、多 Agent 协作** 是当前最活跃的应用方向

学习路线不是线性的——你可以在任何阶段回头补基础，也可以跳到感兴趣的方向深耕。重要的是：

> **持续动手，不要只看不练。** 把代码跑一遍，改一改，再用到你自己的场景里。当你成功用 AI 解决了一个真实问题时，你会发现：所谓"大模型工程师"，不过是把数学原理、工程框架、产品需求三者打通的那个人。

祝学习顺利！🚀

---

*本指南核心参考资料：[Hello-Agents (Datawhale)](https://github.com/datawhalechina/hello-agents)，感谢开源社区的无私贡献。*
