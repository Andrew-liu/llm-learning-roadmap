# 第二部分：工程开发篇

> 预计学习时间：1-3 个月 | 目标：掌握"模型怎么用起来"

---

## 前言：从理论到工程

学完理论篇，你理解了模型的内部原理。但要让模型真正"干活"，还需要工程能力：
- 怎么把模型部署成 API 服务？
- 怎么针对自己的业务场景做微调？
- 怎么让模型访问外部知识库？
- 怎么让模型调用外部工具？

本篇将逐一解决这些问题。

---

## 第 6 章：模型部署框架

### 6.1 部署方案全景

```
                    模型部署方案选型
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
    本地开发          小规模生产        大规模生产
        │                │                │
     Ollama           vLLM            vLLM / SGLang
   (一行命令)      (OpenAI兼容)      (高吞吐+优化)
        │                │                │
    特点:             特点:             特点:
    - 极简安装        - 高性能          - PagedAttention
    - GGUF格式        - 批处理          - Continuous Batching
    - CPU也能跑       - 兼容OpenAI      - Tensor Parallel
```

### 6.2 Ollama：本地开发首选

**Ollama 是什么？** 一个让你像用 Docker 管理容器一样管理大模型的工具。一行命令就能在本地运行各种开源大模型。

#### 6.2.1 安装与基本使用

```bash
# macOS / Linux 安装
curl -fsSL https://ollama.com/install.sh | sh

# Windows 直接下载安装包: https://ollama.com/download

# 下载并运行模型
ollama run qwen3:8b           # Qwen3 8B
ollama run qwen3:32b          # Qwen3 32B (需要较大内存)
ollama run deepseek-r1:8b     # DeepSeek R1 8B

# 查看已下载的模型
ollama list

# 用 API 方式调用 (兼容 OpenAI 格式)
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:8b",
    "messages": [{"role": "user", "content": "你好"}]
  }'
```

#### 6.2.2 Python 调用 Ollama

```python
"""用 OpenAI SDK 调用本地 Ollama 服务"""
from openai import OpenAI

# Ollama 默认在 11434 端口提供 OpenAI 兼容接口
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # Ollama 不需要真实 API key
)

response = client.chat.completions.create(
    model="qwen3:8b",
    messages=[
        {"role": "system", "content": "你是一个专业的技术顾问。"},
        {"role": "user", "content": "解释一下 Docker 和虚拟机的区别。"}
    ],
    temperature=0.7,
)

print(response.choices[0].message.content)
```

#### 6.2.3 Ollama 适用场景

| 适合 | 不适合 |
|------|--------|
| 本地开发调试 | 高并发生产环境 |
| 学习和实验 | 需要极致性能 |
| 隐私敏感场景 | 多 GPU 并行 |
| 快速原型验证 | 需要精细控制推理参数 |

### 6.3 vLLM：生产部署首选

**vLLM 是什么？** 一个高性能的大模型推理引擎，被广泛用于生产环境。核心创新是 PagedAttention——像操作系统管理内存页一样管理 KV-Cache。

#### 6.3.1 PagedAttention 原理

```
传统 KV-Cache 管理:
每个请求预分配固定长度的连续显存 → 大量显存浪费（碎片化）

PagedAttention:
把 KV-Cache 分成固定大小的"页"(block) → 按需分配 → 类似虚拟内存

效果: 显存利用率从 ~50% 提升到 ~95%，吞吐提升 2-4 倍
```

#### 6.3.2 vLLM 部署实战

```bash
# 安装
pip install vllm

# 启动 OpenAI 兼容的 API 服务器
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-8B-Instruct \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9 \
    --port 8000

# 多 GPU 部署 (Tensor Parallel)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-32B-Instruct \
    --tensor-parallel-size 2 \
    --dtype bfloat16 \
    --port 8000
```

#### 6.3.3 调用 vLLM 服务

```python
"""调用 vLLM 部署的模型服务"""
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="token-abc123"  # vLLM 默认不验证
)

# 普通对话
response = client.chat.completions.create(
    model="Qwen/Qwen3-8B-Instruct",
    messages=[
        {"role": "user", "content": "写一个 Python 快速排序"}
    ],
    temperature=0.7,
    max_tokens=1024,
)
print(response.choices[0].message.content)

# 流式输出（打字机效果）
stream = client.chat.completions.create(
    model="Qwen/Qwen3-8B-Instruct",
    messages=[{"role": "user", "content": "讲一个笑话"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

#### 6.3.4 vLLM 离线批量推理

```python
"""不启动服务器，直接用 Python API 批量推理"""
from vllm import LLM, SamplingParams

# 加载模型
llm = LLM(
    model="Qwen/Qwen3-8B-Instruct",
    dtype="bfloat16",
    max_model_len=8192,
)

# 批量推理（vLLM 会自动做 continuous batching）
prompts = [
    "用一句话解释量子计算",
    "Python 和 Java 的主要区别是什么",
    "推荐 3 本编程入门书籍",
]

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.8,
    max_tokens=256,
)

outputs = llm.generate(prompts, sampling_params)
for output in outputs:
    print(f"问: {output.prompt[:30]}...")
    print(f"答: {output.outputs[0].text}\n")
```

### 6.4 SGLang：结构化生成利器

SGLang 的核心优势是 **RadixAttention**（基于前缀树的 KV-Cache 复用）和强大的结构化输出能力：

```bash
# 安装
pip install sglang[all]

# 启动服务
python -m sglang.launch_server \
    --model-path Qwen/Qwen3-8B-Instruct \
    --port 8000
```

SGLang 特别适合需要**结构化输出**（JSON、特定格式）的场景。

### 6.5 部署选型决策树

```
你需要什么？
│
├── 本地学习/开发/测试
│   └── → Ollama（简单、免费、一行命令）
│
├── 小团队/单 GPU 生产
│   └── → vLLM（性能好、OpenAI 兼容、社区活跃）
│
├── 大规模高并发生产
│   ├── 需要结构化输出 → SGLang
│   └── 通用场景 → vLLM + Tensor Parallel
│
└── NVIDIA GPU + 极致性能
    └── → TensorRT-LLM（NVIDIA 官方优化）
```

### 6.6 本章小结与学习检查

- [ ] 能用 Ollama 在本地运行一个大模型
- [ ] 能用 vLLM 部署 OpenAI 兼容的 API 服务
- [ ] 知道如何用 Python SDK 调用部署好的模型
- [ ] 理解 PagedAttention 为什么能提升吞吐

**推荐资源：**
- 🔗 [vLLM 官方文档](https://docs.vllm.ai/)
- 🔗 [Ollama 模型库](https://ollama.com/library)
- 🔗 [SGLang GitHub](https://github.com/sgl-project/sglang)

---

## 第 7 章：微调实战 — LoRA / QLoRA / 全参微调

### 7.1 什么时候需要微调？

```
不需要微调的场景:
├── 通用问答（模型自带能力足够）
├── 简单格式要求（用 Prompt 就能控制）
└── 数据量少于 100 条（Prompt 中用 few-shot）

需要微调的场景:
├── 垂直领域专业知识（医疗、法律、金融术语）
├── 特定输出格式（必须严格按某种模板）
├── 风格/语气要求（如品牌专属语气）
├── 成本优化（微调小模型替代大模型调用）
└── 数据充足（至少数百条高质量样本）
```

### 7.2 微调方案对比

| 方案 | 训练参数量 | 显存需求 | 效果 | 适用场景 |
|------|-----------|---------|------|---------|
| 全参微调 | 100% | 极大 (8B→~80GB) | 最好 | 数据充足 + 算力充裕 |
| LoRA | ~1-5% | 中等 (8B→~20GB) | 接近全参 | 大部分场景 |
| QLoRA | ~1-5% | 很小 (8B→~6GB) | 略低于LoRA | 单卡/消费级GPU |

### 7.3 LoRA 原理详解

#### 7.3.1 核心思想

大模型微调时，参数的变化量（ΔW）通常是**低秩**的——也就是说，变化集中在少数几个"方向"上。

LoRA 的思路：不修改原始权重 W，而是额外训练两个小矩阵 A 和 B，让它们的乘积近似 ΔW：

```
原始: output = x × W              (W 是固定的大矩阵)
LoRA: output = x × W + x × B × A  (B和A是可训练的小矩阵)
                 ↑固定    ↑可训练

W 的形状: [d_model, d_model] = [4096, 4096]  → 1600万参数
B 的形状: [d_model, rank] = [4096, 16]       → 6.5万参数
A 的形状: [rank, d_model] = [16, 4096]       → 6.5万参数

节省: 从 1600万 → 13万，减少 99%！
```

#### 7.3.2 关键超参数

| 参数 | 含义 | 推荐值 | 说明 |
|------|------|--------|------|
| rank (r) | 低秩矩阵的秩 | 8~64 | 越大越接近全参微调，但显存越大 |
| alpha | 缩放系数 | 通常 = 2×rank | 控制 LoRA 的影响程度 |
| target_modules | 应用LoRA的层 | q_proj,v_proj | 也可加 k_proj,o_proj,gate等 |
| dropout | LoRA 的 dropout | 0.05~0.1 | 防过拟合 |

### 7.4 LoRA 微调完整代码

```python
"""
用 LoRA 微调 Qwen3-8B 的完整流程
硬件需求: 单卡 RTX 4090 (24GB) 即可
"""
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset


# ============= 1. 加载基础模型 =============
model_name = "Qwen/Qwen3-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# ============= 2. 配置 LoRA =============
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                          # rank，推荐 8-64
    lora_alpha=32,                 # 通常设为 2*r
    lora_dropout=0.05,
    target_modules=[               # 对哪些层应用 LoRA
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

# 把 LoRA 应用到模型上
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出类似: trainable params: 41,943,040 || all params: 8,072,204,288 || trainable%: 0.5194

# ============= 3. 准备训练数据 =============
"""
数据格式 (sft_data.jsonl 的每一行):
{
    "messages": [
        {"role": "system", "content": "你是一个医疗助手"},
        {"role": "user", "content": "头疼怎么办？"},
        {"role": "assistant", "content": "头疼的常见原因包括..."}
    ]
}
"""
dataset = load_dataset("json", data_files="sft_data.jsonl", split="train")

def preprocess(example):
    """把对话格式转成模型输入"""
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=2048,
        padding="max_length",
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

train_dataset = dataset.map(preprocess, remove_columns=dataset.column_names)

# ============= 4. 训练配置 =============
training_args = TrainingArguments(
    output_dir="./lora_output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,    # 等效 batch_size = 2*8 = 16
    learning_rate=2e-4,               # LoRA 用较大学习率
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    gradient_checkpointing=True,      # 节省显存
)

# ============= 5. 开始训练 =============
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)
trainer.train()

# ============= 6. 保存 LoRA 权重 =============
model.save_pretrained("./lora_output/final")
tokenizer.save_pretrained("./lora_output/final")
```

### 7.5 QLoRA：单卡微调大模型

QLoRA = 4bit 量化加载 + LoRA，让消费级 GPU 也能微调大模型：

```python
"""QLoRA: 4bit 量化 + LoRA，6GB 显存也能微调 8B 模型"""
from transformers import BitsAndBytesConfig

# 4bit 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# 加载量化模型
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)

# 后面的 LoRA 配置和训练流程完全一样
model = get_peft_model(model, lora_config)
# ... 训练代码同上
```

### 7.6 微调数据的准备

微调数据的质量**远比数量重要**。100 条高质量数据 > 10000 条低质量数据。

#### 7.6.1 数据构造原则

```
好的微调数据:
✅ 指令清晰、回答准确
✅ 覆盖目标场景的多种情况
✅ 回答风格一致
✅ 包含边界情况和拒绝回答的样本

坏的微调数据:
❌ 回答含错误信息
❌ 同类问题回答风格不统一
❌ 只有正面样本，没有拒绝样本
❌ 数据过于单一，缺乏多样性
```

#### 7.6.2 数据构造示例

```python
"""构造微调数据的实用脚本"""
import json

# 方式 1: 手动编写种子数据
seed_data = [
    {
        "messages": [
            {"role": "system", "content": "你是一个专业的Python编程助手。"},
            {"role": "user", "content": "如何读取一个CSV文件？"},
            {"role": "assistant", "content": "在Python中读取CSV文件，推荐使用pandas库：\n\n```python\nimport pandas as pd\n\n# 读取CSV文件\ndf = pd.read_csv('data.csv')\n\n# 查看前5行\nprint(df.head())\n```\n\n如果CSV文件有中文，可能需要指定编码：\n```python\ndf = pd.read_csv('data.csv', encoding='utf-8')\n```"}
        ]
    },
    # ... 更多样本
]

# 方式 2: 用大模型生成训练数据（Self-Instruct）
# 用 GPT-4 / Claude 根据种子数据生成更多类似样本

# 保存为 JSONL 格式
with open("sft_data.jsonl", "w", encoding="utf-8") as f:
    for item in seed_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
```

### 7.7 LoRA 推理：合并与不合并

```python
"""微调完成后的推理方式"""
from peft import PeftModel

# 方式 1: 不合并（开发阶段，方便切换不同 LoRA）
base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B-Instruct")
model = PeftModel.from_pretrained(base_model, "./lora_output/final")
# 推理时 LoRA 权重会自动加上

# 方式 2: 合并（生产部署，推理更快）
merged_model = model.merge_and_unload()  # 把 LoRA 合并进基础模型
merged_model.save_pretrained("./merged_model")
# 之后就可以像普通模型一样用 vLLM 部署
```

### 7.8 微调最佳实践

| 实践 | 说明 |
|------|------|
| 先小数据验证 | 用 50-100 条数据先跑通流程，确认格式正确 |
| 留验证集 | 10-20% 数据做验证，监控 loss 是否过拟合 |
| 学习率从小试 | LoRA 推荐 1e-4 ~ 5e-4，全参推荐 1e-5 ~ 5e-5 |
| 不要过拟合 | 训练 2-3 个 epoch 通常够了，loss 不降就停 |
| 数据去重 | 重复数据会导致模型记住特定回答 |
| 评估效果 | 用人工评估 + 自动指标，不能只看 loss |

### 7.9 本章小结与学习检查

- [ ] 知道什么场景需要微调，什么场景用 Prompt 就够
- [ ] 理解 LoRA 的低秩分解原理
- [ ] 能跑通一次完整的 LoRA 微调流程
- [ ] 知道如何准备高质量的微调数据

**推荐资源：**
- 📄 论文：*LoRA* (2021)
- 🔗 [HuggingFace PEFT 教程](https://huggingface.co/docs/peft)
- 🔗 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — 一站式微调框架

---

## 第 8 章：RAG 系统 — 从入门到生产级

### 8.1 什么是 RAG？

**RAG (Retrieval-Augmented Generation)** = 检索增强生成。简单说就是：

> 让大模型在回答问题前，先去知识库里搜索相关资料，然后基于资料生成回答。

```
不用 RAG:
用户: "我们公司的报销流程是什么？"
模型: "一般来说，公司报销需要填写报销单..." ← 瞎编的！模型不知道你公司的规定

用 RAG:
用户: "我们公司的报销流程是什么？"
     ↓ 先检索
知识库: 找到《员工手册-报销制度.pdf》中的相关段落
     ↓ 把检索结果给模型
模型: "根据公司规定，报销需要先在OA系统提交申请，附上发票照片..." ← 基于真实文档回答
```

### 8.2 RAG 的完整架构

```
┌─────────────────── 离线阶段（建库）───────────────────┐
│                                                        │
│  原始文档 → 文档切分(Chunking) → Embedding → 向量数据库 │
│  (PDF/网页/...)  (分成小段)    (文本→向量)   (存储索引)  │
│                                                        │
└────────────────────────────────────────────────────────┘

┌─────────────────── 在线阶段（查询）───────────────────┐
│                                                        │
│  用户问题 → Embedding → 向量检索 → Top-K 相关文档       │
│                                        ↓               │
│         最终回答 ← LLM 生成 ← Prompt(问题 + 检索结果)   │
│                                                        │
└────────────────────────────────────────────────────────┘
```

### 8.3 核心组件详解

#### 8.3.1 文档切分（Chunking）

文档通常很长（几十页 PDF），但向量检索的粒度需要是"段落级"的。切分策略：

| 策略 | 方法 | 优缺点 |
|------|------|--------|
| 固定长度 | 每 512 个字符切一段 | 简单，但可能切断句子 |
| 按句子/段落 | 以换行/句号为界 | 语义完整，但长度不均 |
| 递归切分 | 先按段落切，太长则按句子切 | 效果好，推荐 |
| 语义切分 | 根据语义相似度判断分割点 | 效果最好，计算量大 |

```python
"""文档切分示例"""
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,       # 每段最大 512 字符
    chunk_overlap=50,     # 相邻段重叠 50 字符（避免信息丢失）
    separators=["\n\n", "\n", "。", "，", " "],  # 优先按段落切
)

text = "这是一篇很长的文档..."
chunks = splitter.split_text(text)
```

#### 8.3.2 Embedding 模型

Embedding 模型把文本转成高维向量（如 1024 维），语义相似的文本在向量空间中距离近：

```python
"""使用 Embedding 模型"""
from sentence_transformers import SentenceTransformer

# 推荐模型: BGE-M3 (多语言，效果好)
embed_model = SentenceTransformer("BAAI/bge-m3")

# 把文本转成向量
texts = ["量子计算是什么", "量子计算机的工作原理", "今天天气如何"]
embeddings = embed_model.encode(texts)

# 计算相似度
from numpy import dot
from numpy.linalg import norm

sim_01 = dot(embeddings[0], embeddings[1]) / (norm(embeddings[0]) * norm(embeddings[1]))
sim_02 = dot(embeddings[0], embeddings[2]) / (norm(embeddings[0]) * norm(embeddings[2]))

print(f"'量子计算是什么' vs '量子计算机的工作原理': {sim_01:.3f}")  # ~0.85 高相似
print(f"'量子计算是什么' vs '今天天气如何': {sim_02:.3f}")          # ~0.15 低相似
```

#### 8.3.3 向量数据库

| 数据库 | 特点 | 适用场景 |
|--------|------|---------|
| ChromaDB | 轻量、嵌入式、Python 原生 | 开发/原型/小规模 |
| FAISS | Meta 开源，极快，纯索引 | 大规模高性能检索 |
| Milvus | 分布式，云原生 | 生产级大规模 |
| Qdrant | Rust 编写，性能优秀 | 中大规模生产 |

### 8.4 最简 RAG 实现（50 行代码）

```python
"""
最简 RAG 系统：50 行代码实现核心功能
依赖: pip install chromadb sentence-transformers openai
"""
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ============= 1. 准备知识库 =============
# 模拟一些知识文档
documents = [
    "Qwen3-235B-A22B 是 Qwen3 家族最大的 MoE 模型，2350 亿总参数，每次激活 220 亿。",
    "LoRA 微调只训练低秩矩阵，参数量仅为原模型的 1-5%，效果接近全参微调。",
    "vLLM 使用 PagedAttention 管理 KV-Cache，显存利用率可达 95%。",
    "RAG 系统通过检索外部知识来增强大模型的回答准确性，减少幻觉。",
    "Flash Attention 通过分块计算避免存储完整的 attention 矩阵，显存从 O(n²) 降到 O(n)。",
]

# ============= 2. 建立向量索引 =============
embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
client = chromadb.Client()
collection = client.create_collection("knowledge_base")

# 存入向量库
collection.add(
    documents=documents,
    ids=[f"doc_{i}" for i in range(len(documents))],
    embeddings=embed_model.encode(documents).tolist(),
)

# ============= 3. 检索 + 生成 =============
def rag_query(question: str, top_k: int = 3) -> str:
    """RAG 查询：检索相关文档 + LLM 生成回答"""
    # 检索
    query_embedding = embed_model.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    context = "\n".join(results["documents"][0])
    
    # 生成
    llm = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    response = llm.chat.completions.create(
        model="qwen3:8b",
        messages=[
            {"role": "system", "content": f"基于以下参考资料回答问题。如果资料中没有相关信息，请说明。\n\n参考资料:\n{context}"},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content

# 测试
print(rag_query("vLLM 为什么性能好？"))
print(rag_query("LoRA 微调的优势是什么？"))
```

### 8.5 生产级 RAG：5 大优化

#### 8.5.1 混合检索（Hybrid Search）

单纯的向量检索对**精确匹配**（如产品编号、人名）效果差。混合检索 = 向量检索 + 关键词检索：

```python
"""混合检索 = 语义检索 + BM25 关键词检索"""
from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:
    def __init__(self, documents, embed_model):
        self.documents = documents
        self.embed_model = embed_model
        
        # 向量检索索引
        self.embeddings = embed_model.encode(documents)
        
        # BM25 关键词检索索引
        tokenized = [doc.split() for doc in documents]  # 简单分词
        self.bm25 = BM25Okapi(tokenized)
    
    def search(self, query, top_k=5, alpha=0.7):
        """
        alpha: 向量检索的权重 (1-alpha 是 BM25 的权重)
        """
        # 向量检索得分
        query_emb = self.embed_model.encode([query])
        vector_scores = np.dot(self.embeddings, query_emb.T).flatten()
        vector_scores = (vector_scores - vector_scores.min()) / (vector_scores.max() - vector_scores.min() + 1e-8)
        
        # BM25 检索得分
        bm25_scores = self.bm25.get_scores(query.split())
        bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-8)
        
        # 加权融合
        final_scores = alpha * vector_scores + (1 - alpha) * bm25_scores
        top_indices = final_scores.argsort()[-top_k:][::-1]
        
        return [self.documents[i] for i in top_indices]
```

#### 8.5.2 Reranker 重排序

初步检索返回 Top-20 结果后，用更精确（但更慢）的重排序模型精选 Top-5：

```python
"""用 Reranker 模型对检索结果重排序"""
from sentence_transformers import CrossEncoder

# 重排序模型（比 Embedding 模型更准确，但更慢）
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

def retrieve_and_rerank(query, initial_results, top_k=3):
    """先粗检索 → 再精排序"""
    # 计算 query 和每个结果的相关性分数
    pairs = [[query, doc] for doc in initial_results]
    scores = reranker.predict(pairs)
    
    # 按分数排序取 Top-K
    ranked = sorted(zip(initial_results, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in ranked[:top_k]]
```

#### 8.5.3 Query Rewriting（查询改写）

用户的问题可能表述不清，用 LLM 先改写成更适合检索的形式：

```python
def rewrite_query(original_query: str, llm_client) -> str:
    """用 LLM 改写用户查询，使其更适合检索"""
    response = llm_client.chat.completions.create(
        model="qwen3:8b",
        messages=[{
            "role": "user",
            "content": f"请将以下用户问题改写为更精确的搜索查询（保持原意，使其更适合在知识库中检索）：\n\n原始问题：{original_query}\n\n改写后的查询："
        }],
        temperature=0,
    )
    return response.choices[0].message.content
```

#### 8.5.4 其他优化

- **多路召回**：同时用多个策略检索，合并结果
- **Parent Document Retriever**：检索小块，但返回包含它的大块（更多上下文）
- **元数据过滤**：按时间、类别等预筛选，缩小检索范围

### 8.6 RAG 评估指标

| 指标 | 衡量什么 | 计算方式 |
|------|---------|---------|
| 检索召回率 | 是否找到了正确文档 | 正确文档被检索到的比例 |
| 答案准确率 | 回答是否正确 | 人工评估或 LLM-as-judge |
| 答案忠实度 | 是否基于检索结果回答 | 检查答案是否能从 context 推出 |
| 答案相关性 | 是否回答了用户的问题 | LLM 评分 |

### 8.7 本章小结与学习检查

- [ ] 能画出 RAG 的完整架构图
- [ ] 理解 Embedding、向量数据库、检索的关系
- [ ] 能实现一个最简 RAG 系统
- [ ] 知道生产级 RAG 有哪些常见优化手段

**推荐资源：**
- 📖 Hello-Agents · 第8章：记忆与检索
- 🔗 [LangChain RAG 教程](https://python.langchain.com/docs/tutorials/rag/)
- 🔗 [ChromaDB 文档](https://docs.trychroma.com/)

---

## 第 9 章：Function Calling 与工具使用

### 9.1 为什么模型需要工具？

大模型的核心能力是"语言理解和生成"，但它有明显的局限：

```
模型不擅长:
- 实时信息（"今天股票多少？" → 训练截止后的信息不知道）
- 精确计算（"1234567 × 7654321 = ?" → 可能算错）
- 外部操作（"帮我发一封邮件" → 模型不能操作外部系统）

解决方案: 给模型提供"工具"（函数），让它在需要时调用
```

### 9.2 Function Calling 工作流程

```
┌──────────────────────────────────────────────────────────┐
│                    Function Calling 流程                   │
│                                                          │
│  用户: "北京今天天气怎么样？"                               │
│    │                                                      │
│    ▼                                                      │
│  模型判断: 需要调用 get_weather 工具                        │
│  模型输出: {"name": "get_weather", "args": {"city":"北京"}}│
│    │                                                      │
│    ▼                                                      │
│  系统执行: 调用真实的天气 API                               │
│  返回结果: {"temperature": 25, "weather": "晴"}           │
│    │                                                      │
│    ▼                                                      │
│  模型生成: "北京今天天气晴朗，气温 25°C，适合户外活动。"     │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

**关键理解**：模型**不会**自己执行工具，它只是输出一个结构化的"调用请求"。真正的执行由你的代码完成。

### 9.3 OpenAI 兼容的 Function Calling

```python
"""
Function Calling 完整示例
演示: 让模型调用天气查询和计算器两个工具
"""
from openai import OpenAI
import json

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# ============= 1. 定义工具 =============
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的当前天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如'北京'、'上海'"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "执行数学计算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '2+3*4'"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

# ============= 2. 工具的实际实现 =============
def get_weather(city: str) -> str:
    """模拟天气 API（实际中调用真实 API）"""
    mock_data = {"北京": "晴, 25°C", "上海": "多云, 22°C"}
    return mock_data.get(city, f"未找到{city}的天气数据")

def calculator(expression: str) -> str:
    """安全计算数学表达式"""
    try:
        result = eval(expression, {"__builtins__": {}})
        return str(result)
    except:
        return "计算错误"

tool_functions = {"get_weather": get_weather, "calculator": calculator}

# ============= 3. 对话循环（含工具调用） =============
def chat_with_tools(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]
    
    # 第一次调用：模型决定是否使用工具
    response = client.chat.completions.create(
        model="qwen3:8b",
        messages=messages,
        tools=tools,
        tool_choice="auto",  # 让模型自己决定
    )
    
    assistant_message = response.choices[0].message
    
    # 如果模型决定调用工具
    if assistant_message.tool_calls:
        messages.append(assistant_message)
        
        # 执行每个工具调用
        for tool_call in assistant_message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            
            # 调用对应的函数
            result = tool_functions[func_name](**func_args)
            
            # 把工具结果加入对话
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })
        
        # 第二次调用：模型基于工具结果生成最终回答
        final_response = client.chat.completions.create(
            model="qwen3:8b",
            messages=messages,
        )
        return final_response.choices[0].message.content
    
    # 如果不需要工具，直接返回回答
    return assistant_message.content

# 测试
print(chat_with_tools("北京今天天气怎么样？"))
print(chat_with_tools("计算 1234 * 5678 的结果"))
print(chat_with_tools("你好，请做个自我介绍"))  # 不需要工具
```

### 9.4 MCP 协议：工具的标准化

**MCP (Model Context Protocol)** 是 Anthropic 提出的开放标准，让模型可以通过统一协议接入各种外部工具和数据源。

#### 9.4.1 为什么需要 MCP？

```
没有 MCP 的世界:
- 每个工具都要自己写 Function Calling 的定义
- 每换一个 LLM 框架，工具接入代码都要重写
- 工具之间无法互通

有了 MCP:
- 工具提供方只需实现一次 MCP Server
- 任何支持 MCP 的 Client (Claude/Qwen/...) 都能直接用
- 类似 USB 接口标准化了外设连接
```

#### 9.4.2 MCP 的架构

```
┌─────────────┐     MCP 协议     ┌─────────────┐
│  MCP Client │ ◀──────────────▶ │  MCP Server │
│  (LLM应用)  │                  │  (工具提供方) │
└─────────────┘                  └─────────────┘
     │                                │
     ▼                                ▼
  Claude Code                    文件系统 Server
  Cursor                         数据库 Server
  自己的 Agent                    搜索引擎 Server
                                 GitHub Server
                                 ...
```

#### 9.4.3 MCP 与 Function Calling 的关系

MCP 不是 Function Calling 的替代，而是其**标准化和扩展**：
- Function Calling：模型侧的能力（决定调用什么工具）
- MCP：工具侧的标准（如何注册和提供工具）

### 9.5 本章小结与学习检查

- [ ] 理解 Function Calling 的完整流程（模型不直接执行）
- [ ] 能实现一个带工具的对话系统
- [ ] 知道 MCP 协议解决什么问题
- [ ] 能定义一个 tool 的 JSON Schema

**推荐资源：**
- 📖 Hello-Agents · 第10章：Agent通信协议
- 🔗 [MCP 官方文档](https://modelcontextprotocol.io/)
- 🔗 [OpenAI Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)

---

## 第二部分总结

完成工程开发篇后，你已经具备了：

1. **部署能力** — 能用 Ollama/vLLM 部署模型为 API 服务
2. **微调能力** — 能用 LoRA/QLoRA 针对特定场景微调模型
3. **RAG 能力** — 能搭建知识检索增强的问答系统
4. **工具调用能力** — 能让模型调用外部函数和服务

这些是构建 AI 应用的核心工程技能。**下一步：** 进入 [第三部分：Agent 智能体篇](./part3_agent.md)，学习如何让 AI 自主规划和执行复杂任务。

---

*参考资料：[Hello-Agents](https://github.com/datawhalechina/hello-agents) 第8、10章*
