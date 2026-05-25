# 第一部分：基础理论篇

> 预计学习时间：0-1 个月 | 目标：理解"模型是怎么炼成的"

---

## 前言：为什么要学理论？

很多人想直接跳到"调 API"或"写 Agent"，觉得理论没用。但在实际开发中，你**一定会遇到**这些问题：

- 模型推理太慢，怎么优化？→ 需要理解 KV-Cache 和量化
- RAG 效果不好，怎么排查？→ 需要理解 Embedding 和 Attention
- 微调后模型变差了，为什么？→ 需要理解训练范式和损失函数
- 长文本处理出问题，怎么办？→ 需要理解 RoPE 和上下文窗口

**理论不是为了考试，而是为了解决实际问题。** 本篇用尽量通俗的语言 + 代码示例，帮你建立对大模型内部工作机制的直觉。

---

## 第 1 章：大模型时代概览

### 1.1 什么是大语言模型（LLM）？

**大语言模型**（Large Language Model）本质上是一个"超级文本预测器"——给它一段文字，它能预测接下来最可能出现的文字。

```
输入: "今天天气真"
模型预测: "好" (概率 0.35) / "不错" (概率 0.28) / "糟糕" (概率 0.15) / ...
```

但当模型足够大（数十亿到数千亿参数）、训练数据足够多（数万亿 token）时，这个"预测下一个词"的能力涌现出了惊人的智能：推理、创作、编程、翻译……

**关键概念解释：**

| 概念 | 通俗解释 | 技术含义 |
|------|---------|---------|
| 参数（Parameter） | 模型"记忆"的数字，类似大脑中的突触连接 | 神经网络的权重矩阵中的数值 |
| Token | 模型处理文本的最小单位（大约3/4个英文单词或1个汉字） | 经过 Tokenizer 分词后的子词片段 |
| 上下文窗口 | 模型一次能"看到"的最大文本长度 | 输入序列的最大 token 数 |
| 推理（Inference） | 让训练好的模型回答问题 | 输入 token 通过模型计算输出 token |
| 训练（Training） | 让模型"学习"大量文本 | 用反向传播优化模型参数 |

### 1.2 大模型的发展历程

从 2017 年至今，大模型的发展可以分为四个阶段：

```
2017          2020          2023          2025
  │             │             │             │
  ▼             ▼             ▼             ▼
架构奠基期    规模法则期     开源觉醒期     Agent融合期
                                            
Transformer   GPT-3(175B)   LLaMA          Qwen3
BERT          PaLM(540B)    Qwen           DeepSeek-V3
GPT-1/2       Chinchilla    DeepSeek       Claude 3.5
              Scaling Law   ChatGPT        原生Tool Use
                            RLHF/DPO       多模态+Agent
```

**各阶段详解：**

**第一阶段 (2017-2019)：架构奠基**
- 2017：Google 发表 *Attention Is All You Need*，提出 Transformer 架构
- 2018：BERT (Google) 证明预训练+微调范式的威力
- 2019：GPT-2 (OpenAI) 展示生成能力，因"太危险"延迟发布

**第二阶段 (2020-2022)：规模法则**
- GPT-3 (175B 参数) 展示了"大力出奇迹"——模型越大，涌现能力越多
- Scaling Law 论文给出最优配方：模型大小、数据量、算力的最佳比例
- 结论：在同等算力下，中等大小模型+更多数据 > 超大模型+少数据

**第三阶段 (2023-2024)：开源觉醒**
- Meta 发布 LLaMA，开源社区爆发
- ChatGPT 引爆 AI 应用浪潮，RLHF 对齐技术成熟
- Qwen、DeepSeek、Mistral 等开源模型能力接近 GPT-4

**第四阶段 (2025+)：Agent 与多模态**
- 模型原生支持工具调用（Function Calling）
- 多模态统一（文本+图像+音频+视频）
- AI Agent 从概念走向生产

### 1.3 主流模型家族

当前大模型生态分为闭源和开源两大阵营：

**闭源模型（通过 API 使用）：**

| 模型 | 公司 | 特点 |
|------|------|------|
| GPT-4o / o1 | OpenAI | 综合能力最强，推理能力突出 |
| Claude 3.5/4 | Anthropic | 长文本处理优秀，代码能力强 |
| Gemini 2.0 | Google | 多模态原生，上下文窗口超长 |

**开源模型（可本地部署）：**

| 模型 | 公司 | 参数规模 | 特点 |
|------|------|---------|------|
| Qwen3 系列 | 阿里巴巴 | 0.6B ~ 235B | 最完整的开源生态，MoE+稠密双轨 |
| DeepSeek-V3 | DeepSeek | 671B (MoE) | 性价比极高，数学/代码强 |
| LLaMA 3.1 | Meta | 8B ~ 405B | 社区生态最大，英文最优 |
| Mistral / Mixtral | Mistral AI | 7B ~ 8x22B | 欧洲开源先锋，MoE 架构 |

### 1.4 Qwen3 家族详解

Qwen3 不是单一模型，而是覆盖各种场景的**模型家族**：

```
                    ┌─────────────────────────┐
                    │      Qwen3 模型家族      │
                    └───────────┬─────────────┘
          ┌─────────────┬──────┴──────┬────────────┐
          ▼             ▼             ▼            ▼
     稠密模型        MoE 模型      多模态模型    代码模型
          │             │             │            │
     Qwen3-0.6B    Qwen3-30B     Qwen3-VL    Qwen3-Coder
     Qwen3-1.7B      -A3B        Qwen3-Omni
     Qwen3-4B     Qwen3-235B
     Qwen3-8B       -A22B
     Qwen3-14B
     Qwen3-32B
```

**选型建议：**
- **学习/个人使用**：Qwen3-8B（单卡 RTX 4090 可跑）
- **企业级应用**：Qwen3-32B（效果与成本的平衡）
- **追求极致效果**：Qwen3-235B-A22B（MoE，激活参数仅 22B）
- **代码任务**：Qwen3-Coder
- **图文理解**：Qwen3-VL

### 1.5 动手：跑通你的第一个大模型

**方式一：用 Ollama 本地运行（最简单）**

```bash
# 安装 Ollama（macOS/Linux）
curl -fsSL https://ollama.com/install.sh | sh

# 下载并运行 Qwen3-8B
ollama run qwen3:8b

# 直接对话
>>> 用一句话解释什么是 Transformer
```

**方式二：用 Python + HuggingFace Transformers**

```bash
# 安装依赖
pip install transformers>=4.51.0 torch>=2.1.0 accelerate
```

```python
"""
Qwen3 Hello World - 最简单的本地推理示例
硬件要求: 至少 16GB 显存 (BF16) 或 6GB 显存 (4bit 量化)
"""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 1. 加载模型和 tokenizer
model_name = "Qwen/Qwen3-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,   # bfloat16 精度，节省显存
    device_map="auto",             # 自动选择可用 GPU
)

# 2. 构造对话消息
messages = [
    {"role": "system", "content": "你是一个乐于助人的 AI 助手。"},
    {"role": "user", "content": "用一句话解释什么是 Transformer。"}
]

# 3. 用 chat template 把消息转换成模型能理解的格式
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False  # Qwen3 特有：是否启用思考模式
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

# 4. 让模型生成回复
with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
    )

# 5. 解码模型输出
response = tokenizer.decode(
    output_ids[0][inputs.input_ids.shape[-1]:],
    skip_special_tokens=True
)
print(f"Qwen3: {response}")
```

**方式三：通过 API 调用（无需 GPU）**

```python
"""
通过 OpenAI 兼容 API 调用 Qwen3
适用于没有 GPU 或使用云端服务的情况
"""
from openai import OpenAI

# 如果使用阿里云 DashScope
client = OpenAI(
    api_key="your-api-key",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

response = client.chat.completions.create(
    model="qwen-plus",  # 或 qwen-turbo, qwen-max
    messages=[
        {"role": "system", "content": "你是一个乐于助人的助手。"},
        {"role": "user", "content": "什么是大语言模型？请用小学生能理解的方式解释。"}
    ]
)

print(response.choices[0].message.content)
```

### 1.6 本章小结与学习检查

学完本章后，你应该能回答：

- [ ] 大语言模型的本质是什么？（预测下一个 token）
- [ ] 大模型发展经历了哪几个阶段？
- [ ] 开源模型和闭源模型各有什么代表？
- [ ] 如何选择适合自己场景的模型？
- [ ] 能在本地或通过 API 成功运行一个大模型

**推荐资源：**
- 📖 Hello-Agents · 第2章：Agent发展历史
- 🎥 吴恩达《Generative AI for Everyone》（入门级，非技术人员也能看）
- 🔗 [Qwen 官方文档](https://qwen.readthedocs.io/)

---

## 第 2 章：Transformer 架构核心

### 2.1 为什么需要理解 Transformer？

**所有**当前主流大模型（GPT、Claude、Qwen、LLaMA、DeepSeek）都基于 Transformer 架构。理解它就像理解计算机的 CPU 架构——你不需要能手搓一个 CPU，但你需要知道它怎么工作，才能写出高效的程序。

### 2.2 Transformer 之前：RNN 的困境

在 Transformer 之前，处理文本序列的主流方法是 RNN (循环神经网络) / LSTM：

```
RNN 处理方式（顺序处理，一个接一个）：

"我" → [RNN] → h1
"爱" → [RNN] → h2（依赖 h1）
"学" → [RNN] → h3（依赖 h2）
"习" → [RNN] → h4（依赖 h3）
```

**RNN 的三大问题：**

1. **无法并行**：必须按顺序处理，一个 token 算完才能算下一个，GPU 利用率极低
2. **长距离遗忘**：处理到第 1000 个词时，几乎已经"忘了"第 1 个词说了什么
3. **梯度消失/爆炸**：反向传播经过太多步骤后，梯度要么消失要么爆炸，训练不稳定

### 2.3 Attention 机制：核心直觉

Transformer 的核心创新是 **Self-Attention**（自注意力）机制。它的核心思想是：

> **让序列中的每个词都能直接"看到"所有其他词，一步到位。**

```
Transformer 处理方式（并行处理，每个词都能看到所有词）：

"我" ←→ "爱" ←→ "学" ←→ "习"
  ↕         ↕         ↕         ↕
所有词同时互相交流，一步完成
```

用一个生活化的比喻来理解：

> **图书馆找书比喻：**
> 
> 你走进图书馆，想找关于"机器学习"的资料。
> 
> - **你的问题**就是 **Query**（"我想了解机器学习"）
> - 书架上每本书的**标题**就是 **Key**（如"深度学习入门"、"做菜指南"、"强化学习"）
> - 每本书的**内容**就是 **Value**
> 
> Attention 做的事情：
> 1. 把你的问题 (Q) 和每本书标题 (K) 做匹配 → 得到相关性分数
> 2. 分数高的书（如"深度学习入门"）权重大，分数低的（如"做菜指南"）权重小
> 3. 按权重加权汇总所有书的内容 (V) → 得到你要的答案

### 2.4 Self-Attention 的数学原理

Attention 的核心公式：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**逐步拆解这个公式：**

**第一步：生成 Q、K、V**

每个输入 token 的 embedding（向量表示），通过三个不同的线性变换，生成三个向量：

```
输入 token embedding: x (维度 d_model, 如 4096)

Query: q = x × W_Q    "我要查什么"
Key:   k = x × W_K    "我能提供什么信息的标签"
Value: v = x × W_V    "我实际包含的信息"
```

**第二步：计算注意力分数（QK^T）**

每个 Query 和所有 Key 做点积，得到"相关性分数"：

```
假设序列 = ["我", "爱", "学", "习"]

       Key_我  Key_爱  Key_学  Key_习
Query_我 [0.8    0.1    0.05   0.05]  ← "我"最关注自己
Query_爱 [0.3    0.4    0.2    0.1 ]  ← "爱"关注"我"和自己
Query_学 [0.1    0.2    0.5    0.2 ]  ← "学"最关注自己和"习"
Query_习 [0.1    0.1    0.3    0.5 ]  ← "习"最关注自己和"学"
```

**第三步：缩放（除以 √d_k）**

为什么要除以 √d_k？因为当维度 d_k 很大时，点积的数值会很大，导致 softmax 后的梯度几乎为零（梯度消失）。除以 √d_k 让数值回到合理范围。

```python
# 如果不缩放，d_k=64 时点积可能到 50-100
# softmax([50, 100]) ≈ [0.0000, 1.0000]  ← 梯度消失！
# 缩放后 softmax([6.25, 12.5]) ≈ [0.002, 0.998]  ← 好得多
```

**第四步：Softmax 归一化**

把分数变成 0-1 之间的概率（权重），所有权重加起来 = 1。

**第五步：加权求和（× V）**

用权重对所有 Value 做加权平均，得到最终输出。

### 2.5 Multi-Head Attention：多角度看问题

单个 Attention 只能学到一种"关注模式"。Multi-Head 的思路是**同时从多个角度看**：

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$

```
比如对句子"小明把球踢给了小红"：

Head 1 (语法关系): "踢" → 关注主语"小明"和宾语"球"
Head 2 (语义关系): "踢" → 关注动作对象"给""小红"  
Head 3 (位置关系): "踢" → 关注相邻的"把""球"
Head 4 (指代关系): "她" → 关注先行词"小红"
...

每个 Head 独立学习不同的关注模式，最后拼接起来。
```

**代码实现：**

```python
"""
从零实现 Multi-Head Attention
每一行都有详细注释，确保零基础也能理解
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        """
        参数说明：
        - d_model: 模型的隐藏层维度（如 Qwen3-8B 是 4096）
        - num_heads: 注意力头的数量（如 32 个头）
        - 每个头的维度 = d_model / num_heads（如 4096/32 = 128）
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # 三个线性变换：生成 Q、K、V
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        # 输出投影
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        """
        x 的形状: [batch_size, seq_len, d_model]
        比如一批 2 个句子，每个 10 个 token，每个 token 4096 维
        """
        batch_size, seq_len, _ = x.shape

        # 步骤 1: 线性投影得到 Q, K, V
        Q = self.W_q(x)  # [batch, seq_len, d_model]
        K = self.W_k(x)
        V = self.W_v(x)

        # 步骤 2: 拆成多个头
        # [batch, seq_len, d_model] → [batch, num_heads, seq_len, d_k]
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 步骤 3: 计算注意力分数 QK^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 步骤 4: 因果掩码（让每个位置只能看到之前的位置）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 步骤 5: Softmax 得到注意力权重
        attn_weights = F.softmax(scores, dim=-1)

        # 步骤 6: 用权重对 V 加权求和
        context = torch.matmul(attn_weights, V)

        # 步骤 7: 拼接所有头的输出
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )

        # 步骤 8: 最终线性投影
        output = self.W_o(context)
        return output


# 测试
batch_size, seq_len, d_model = 2, 10, 512
x = torch.randn(batch_size, seq_len, d_model)
mha = MultiHeadAttention(d_model=512, num_heads=8)
output = mha(x)
print(f"输入形状: {x.shape}")      # [2, 10, 512]
print(f"输出形状: {output.shape}")  # [2, 10, 512]  形状不变！
```

### 2.6 Transformer Block 完整结构

一个 Transformer Block（层）由以下组件按顺序组成：

```
输入 x
  │
  ├──────────────────────────┐
  ▼                          │ (残差连接)
RMSNorm                      │
  │                          │
  ▼                          │
Multi-Head Attention         │
  │                          │
  ▼                          │
  + ◀────────────────────────┘  x' = Attention(Norm(x)) + x
  │
  ├──────────────────────────┐
  ▼                          │ (残差连接)
RMSNorm                      │
  │                          │
  ▼                          │
Feed Forward (SwiGLU)        │
  │                          │
  ▼                          │
  + ◀────────────────────────┘  output = FFN(Norm(x')) + x'
  │
  ▼
输出
```

**关键概念：**
- **残差连接**：把输入直接加到输出上（`output = layer(x) + x`），防止深层网络梯度消失
- **RMSNorm**：归一化层，让数值保持在合理范围
- **Pre-Norm**：先 Norm 再计算（Qwen3 采用），比 Post-Norm 训练更稳定

一个完整的模型就是**N 个这样的 Block 堆叠**。比如 Qwen3-8B 有 32 层，Qwen3-32B 有 64 层。

### 2.7 Decoder-Only 架构与因果掩码

Qwen3、GPT、LLaMA 都是 **Decoder-Only** 架构。核心特征是**因果掩码（Causal Mask）**：

```
因果掩码矩阵（下三角）：

位置    0    1    2    3    4
  0   [ 1    0    0    0    0 ]  ← 位置0只能看到自己
  1   [ 1    1    0    0    0 ]  ← 位置1能看到0和1
  2   [ 1    1    1    0    0 ]  ← 位置2能看到0、1、2
  3   [ 1    1    1    1    0 ]  ← 位置3能看到0、1、2、3
  4   [ 1    1    1    1    1 ]  ← 位置4能看到全部

1 = 可以看到，0 = 看不到（设为 -∞）
```

**为什么需要因果掩码？**

因为语言模型的任务是"预测下一个词"。如果位置 3 在预测时能看到位置 4 的内容，那就相当于"作弊"——看到了答案再预测，模型学不到任何东西。

```python
import torch

def make_causal_mask(seq_len: int) -> torch.Tensor:
    """生成因果掩码：下三角矩阵"""
    return torch.tril(torch.ones(seq_len, seq_len))

print(make_causal_mask(5))
# tensor([[1., 0., 0., 0., 0.],
#         [1., 1., 0., 0., 0.],
#         [1., 1., 1., 0., 0.],
#         [1., 1., 1., 1., 0.],
#         [1., 1., 1., 1., 1.]])
```

### 2.8 训练 vs 推理：两种完全不同的模式

这是初学者最容易混淆的地方：

| 对比项 | 训练模式 | 推理模式 |
|--------|---------|---------|
| 输入 | 一整句话（如"我爱学习编程"） | 逐个 token 生成 |
| 并行性 | 所有位置并行计算 | 每次只生成一个新 token |
| 目标 | 学习预测下一个 token | 输出有用的回答 |
| 因果掩码 | 必须用（防止看到未来） | 天然满足（只有过去的 token） |
| 关键优化 | Flash Attention（省显存） | KV-Cache（省重复计算） |

**训练模式的 loss 计算：**

```
输入: "我 爱 学 习"
                      
预测目标:  "爱" "学" "习" "[结束]"
模型预测:  "爱" "吃" "习" "[结束]"
                  ↑
              这里预测错了，loss 大
              
Loss = -平均(log P(正确token | 前面的tokens))
```

### 2.9 本章小结与学习检查

- [ ] 能说出 RNN 的三大缺点是什么
- [ ] 能用"图书馆找书"比喻解释 Q、K、V 的含义
- [ ] 理解 Multi-Head Attention 为什么要"多头"
- [ ] 知道因果掩码的作用是什么
- [ ] 理解训练和推理模式的区别

**推荐资源：**
- 📖 Hello-Agents · 第3章：大语言模型基础
- 📄 论文：*Attention Is All You Need* (2017)
- 🔗 [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)（图解 Transformer，强烈推荐）
- 🎥 3Blue1Brown: *But what is a GPT?*（视觉化理解）

---

## 第 3 章：大模型关键技术

> 现代大模型在标准 Transformer 基础上做了多项改进，每一项都对性能有显著影响

### 3.1 RoPE：旋转位置编码

#### 3.1.1 为什么需要位置编码？

Attention 机制本身是**位置无关**的。把"我打你"和"你打我"的 token 顺序交换后，Attention 的计算结果是一样的（因为它只看内容相似度，不看顺序）。但语言明显有顺序，所以需要某种方式告诉模型"每个 token 在什么位置"。

#### 3.1.2 位置编码的演进

```
固定正弦编码 → 可学习绝对位置 → 相对位置编码 → RoPE（当前主流）
(Transformer)    (BERT/GPT-2)      (T5)        (LLaMA/Qwen3)
```

#### 3.1.3 RoPE 的核心思想（直觉理解）

想象一个钟表的秒针。秒针的**角度**代表位置：
- 位置 0 → 角度 0°
- 位置 1 → 角度 10°
- 位置 2 → 角度 20°
- ...

RoPE 做的事情就是：**把每个 token 的 Q 和 K 向量"旋转"一个与位置相关的角度**。

神奇的数学性质是：**两个旋转后向量的点积（Q·K），只取决于它们位置的差值（相对距离）**。

这意味着模型不需要知道绝对位置（"我在位置 100"），只需要感知相对距离（"我们之间隔了 5 个词"），这更符合人类理解语言的方式。

#### 3.1.4 RoPE 实现代码

```python
"""
RoPE 旋转位置编码 - 逐行详解版
所有现代开源大模型（Qwen3/LLaMA/DeepSeek）都使用 RoPE
"""
import torch


def precompute_rope_freqs(dim: int, max_seq_len: int, base: float = 10000.0):
    """
    预计算旋转频率表
    
    核心思想：不同维度用不同"转速"的钟表
    - 低维度（高频）：变化快，捕捉近距离关系
    - 高维度（低频）：变化慢，捕捉远距离关系
    """
    # 频率公式: theta_i = 1 / (base^(2i/dim))
    # i=0 时频率最高（变化最快），i=dim/2-1 时频率最低
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    
    # 位置序列: 0, 1, 2, ..., max_seq_len-1
    positions = torch.arange(max_seq_len).float()
    
    # 外积：每个位置 × 每个频率 = 旋转角度
    angles = torch.outer(positions, freqs)  # [max_seq_len, dim/2]
    
    # 复制维度对齐
    angles = torch.cat([angles, angles], dim=-1)  # [max_seq_len, dim]
    
    return torch.cos(angles), torch.sin(angles)


def apply_rope(q, k, cos, sin):
    """
    将旋转位置编码应用到 Q 和 K 上
    q, k: [batch, num_heads, seq_len, head_dim]
    cos, sin: [seq_len, head_dim]
    """
    def rotate_half(x):
        """把向量拆成两半，后半取负号后和前半交换"""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)
    
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    # 旋转公式: q' = q * cos + rotate_half(q) * sin
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot
```

#### 3.1.5 长上下文扩展

原始 RoPE 的 base=10000，在超出训练长度时效果会急剧下降。Qwen3 通过技术改进支持 128K 甚至 1M 上下文：

| 方法 | 原理 | Qwen3 采用 |
|------|------|-----------|
| Position Interpolation | 缩放位置索引 | ❌ |
| NTK-Aware Scaling | 调整 base 参数 | 部分 |
| YaRN | 分频段处理（高频不变，低频插值） | ✅ |

### 3.2 GQA：分组查询注意力

#### 3.2.1 问题背景

标准 Multi-Head Attention 中，每个 head 都有独立的 K 和 V。在推理时需要缓存所有的 K 和 V（即 KV-Cache），这会占用大量显存：

```
KV-Cache 显存 = 2 × num_layers × num_heads × seq_len × head_dim × 2bytes(bf16)

以 Qwen3-32B 为例（如果用标准 MHA）：
= 2 × 64层 × 64头 × 32K上下文 × 128维 × 2字节
= 约 32GB 仅用于 KV-Cache！
```

#### 3.2.2 解决方案：GQA

**GQA (Grouped Query Attention)** 的思路：多个 Query head **共享**同一组 Key/Value head。

```
标准 MHA（每个Q头都有自己的KV头）：
Q heads: [Q1] [Q2] [Q3] [Q4] [Q5] [Q6] [Q7] [Q8]
K heads: [K1] [K2] [K3] [K4] [K5] [K6] [K7] [K8]
V heads: [V1] [V2] [V3] [V4] [V5] [V6] [V7] [V8]

GQA（每4个Q头共享1组KV头）：
Q heads: [Q1] [Q2] [Q3] [Q4] │ [Q5] [Q6] [Q7] [Q8]
K heads: [────── K1 ──────]  │ [────── K2 ──────]
V heads: [────── V1 ──────]  │ [────── V2 ──────]

KV-Cache 节省 4 倍！
```

Qwen3-32B 的配置：64 个 Q head，8 个 KV head → 节省 **8 倍** KV-Cache 显存。

### 3.3 SwiGLU：更优的激活函数

原始 Transformer 用 ReLU，现代模型用 **SwiGLU**：

```
原始 FFN:    output = ReLU(x × W1) × W2
SwiGLU FFN:  output = (Swish(x × W_gate) ⊙ (x × W_up)) × W_down
```

SwiGLU 引入了**门控机制**——用一个分支（gate）来控制另一个分支（up）的信息流通。实验证明 SwiGLU 在同等参数量下效果优于 ReLU 和 GELU。

```python
"""SwiGLU 实现"""
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.W_gate = nn.Linear(d_model, d_ffn, bias=False)  # 门控分支
        self.W_up = nn.Linear(d_model, d_ffn, bias=False)    # 内容分支
        self.W_down = nn.Linear(d_ffn, d_model, bias=False)  # 输出投影

    def forward(self, x):
        gate = F.silu(self.W_gate(x))   # Swish 激活 = x * sigmoid(x)
        up = self.W_up(x)               # 内容
        return self.W_down(gate * up)    # 门控 × 内容，再投影回原始维度
```

### 3.4 RMSNorm：更高效的归一化

LayerNorm 需要计算均值和方差两个统计量。**RMSNorm** 只用 RMS（均方根），更快且效果接近：

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # RMS = sqrt(mean(x^2))
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight
```

### 3.5 MoE：混合专家模型

#### 3.5.1 直觉理解

想象一个大型医院：
- **传统模型**（稠密）= 一个全科大夫看所有病人（参数全用上）
- **MoE 模型**（稀疏）= 128 个专科大夫，每个病人只看 8 个最相关的科室

Qwen3-235B-A22B 的含义：**总共 235B 参数（128 个专家），但每个 token 只激活 22B 参数（8 个专家）**。好处是：
- 模型知识量很大（235B 参数的容量）
- 推理计算量小（只用 22B 参数的算力）

#### 3.5.2 MoE 工作流程

```
输入 token x
    │
    ▼
┌─────────┐
│ Router  │ ← 一个简单的线性层，输出 128 个分数
│(门控网络)│
└────┬────┘
     │ 选 Top-8 分数最高的专家
     │
     ├──▶ Expert_3  (权重 0.25) ──┐
     ├──▶ Expert_17 (权重 0.20) ──┤
     ├──▶ Expert_42 (权重 0.15) ──┤
     ├──▶ Expert_89 (权重 0.12) ──┼──▶ 加权求和 ──▶ 输出
     ├──▶ Expert_5  (权重 0.10) ──┤
     ├──▶ Expert_91 (权重 0.08) ──┤
     ├──▶ Expert_66 (权重 0.06) ──┤
     └──▶ Expert_7  (权重 0.04) ──┘
     
     其余 120 个专家不参与计算（节省算力）
```

#### 3.5.3 MoE 的工程难点

1. **负载均衡**：避免所有 token 都涌向少数"热门"专家（需要 auxiliary loss）
2. **显存占用**：虽然激活参数少，但所有专家参数都要加载到显存
3. **通信开销**：分布式部署时，token 需要路由到不同 GPU 上的专家

### 3.6 本章小结与学习检查

- [ ] 能解释 RoPE 为什么比固定位置编码好（相对位置 vs 绝对位置）
- [ ] 能解释 GQA 如何节省显存（KV head 共享）
- [ ] 理解 MoE 的"总参数大、激活参数小"是什么意思
- [ ] 知道 SwiGLU 和 RMSNorm 分别替代了什么

**推荐资源：**
- 📄 论文：*RoFormer* (2021), *GQA* (2023), *Switch Transformer* (2021)
- 🔗 [Qwen3 模型配置解析](https://huggingface.co/Qwen)

---

## 第 4 章：训练范式 — 从预训练到对齐

### 4.1 大模型训练的三个阶段

大模型的能力来自一个精心设计的多阶段训练流程：

```
┌──────────┐      ┌──────────┐      ┌──────────────┐
│  预训练   │ ───▶ │   SFT    │ ───▶ │  RLHF / DPO  │
│ Pretrain  │      │  微调    │      │   偏好对齐    │
└──────────┘      └──────────┘      └──────────────┘
     │                  │                    │
     ▼                  ▼                    ▼
 学习语言知识       学习对话格式         学习人类偏好
 （世界知识）     （指令跟随）        （有帮助+无害）
     │                  │                    │
     ▼                  ▼                    ▼
 数据: 互联网文本   数据: 人工标注对话   数据: 人类偏好排序
 规模: 万亿 token   规模: 数万~数十万    规模: 数万对比对
 算力: 数千 GPU月   算力: 数十 GPU天     算力: 数十 GPU天
```

### 4.2 预训练：知识的来源

#### 4.2.1 预训练目标

预训练只有一个极简的目标：**预测下一个 token**（Next Token Prediction）。

```
训练样本: "人工智能是计算机科学的一个分支"

模型需要学会:
- P("工"|"人") 应该高
- P("智"|"人工") 应该高  
- P("能"|"人工智") 应该高
- P("是"|"人工智能") 应该高
- ...
```

这个看似简单的目标，在海量数据 + 大规模参数下，居然能涌现出推理、创作、翻译等高级能力。这是大模型最令人惊奇的地方。

#### 4.2.2 数据是关键

预训练数据的质量和多样性决定了模型的"知识面"：

| 数据来源 | 内容 | 作用 |
|---------|------|------|
| 互联网网页 | Common Crawl 等 | 通用知识、语言能力 |
| 书籍 | 各类出版物 | 深度知识、长文本能力 |
| 学术论文 | ArXiv、学术期刊 | 学术知识、推理能力 |
| 代码 | GitHub | 编程能力、逻辑推理 |
| 百科 | Wikipedia | 结构化事实知识 |
| 数学 | 数学题、证明 | 数学推理能力 |

Qwen3 的预训练数据量达到 **~36 万亿 token**，覆盖 119 种语言。

#### 4.2.3 Scaling Law（缩放法则）

2020 年 OpenAI 和 2022 年 Chinchilla 论文给出了重要结论：

```
最优训练配方：
- 参数量 N 和数据量 D 应该等比例增长
- Chinchilla 法则: 最优数据量 ≈ 20 × 参数量
- 例: 7B 参数的模型应该用 ~140B token 训练

实践中的权衡：
- 推理成本与模型大小正比，但与数据量无关
- 所以实际中倾向于"小模型 + 更多数据"（over-training）
- Qwen3-8B 用了远超 Chinchilla 最优量的数据 → 推理便宜但效果好
```

### 4.3 SFT：监督微调

#### 4.3.1 为什么预训练后还需要 SFT？

预训练完成后，模型已经"很有知识"，但它不会"好好说话"：

```
预训练模型（base model）的行为：
用户输入: "什么是量子计算？"
模型输出: "什么是量子纠缠？什么是超导？量子计算机的发展历史..."
          ↑ 它在"续写"你的文本，而不是"回答"你的问题！

SFT 后模型（chat model）的行为：
用户输入: "什么是量子计算？"  
模型输出: "量子计算是一种利用量子力学原理进行计算的技术。与传统计算机使用
          二进制位(0或1)不同，量子计算机使用量子比特..."
          ↑ 它学会了"回答问题"的格式
```

#### 4.3.2 SFT 数据格式（ChatML）

```json
{
  "messages": [
    {"role": "system", "content": "你是一个乐于助人的AI助手。"},
    {"role": "user", "content": "解释一下什么是机器学习？"},
    {"role": "assistant", "content": "机器学习是人工智能的一个子领域..."}
  ]
}
```

SFT 只需要**数万到数十万条**高质量对话数据，相比预训练的万亿 token 少了几个数量级。

#### 4.3.3 SFT 的核心代码流程

```python
"""
SFT 训练的核心流程（简化版）
实际生产中通常使用 TRL/Axolotl/LLaMA-Factory 等框架
"""
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset

# 1. 加载模型
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

# 2. 加载数据（ChatML 格式的对话数据）
dataset = load_dataset("json", data_files="sft_data.jsonl")

# 3. 数据预处理：把对话转成 token
def preprocess(example):
    text = tokenizer.apply_chat_template(
        example["messages"], tokenize=False
    )
    return tokenizer(text, truncation=True, max_length=2048)

tokenized_dataset = dataset.map(preprocess)

# 4. 训练配置
training_args = TrainingArguments(
    output_dir="./sft_output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    bf16=True,
)

# 5. 开始训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
)
trainer.train()
```

### 4.4 RLHF：从人类反馈中学习

#### 4.4.1 为什么 SFT 不够？

SFT 教会了模型"怎么回答"，但不能保证回答的**质量**。同一个问题可能有很多"格式正确但内容有害"的回答：

```
问题: "如何提高学习效率？"

回答A（好）: "首先制定计划，分解目标..."
回答B（坏）: "不需要学习，直接作弊就好了..."

两种回答格式都"正确"，但人类明显偏好 A。
RLHF 就是教模型学会"人类更喜欢哪种回答"。
```

#### 4.4.2 RLHF 三步走

```
步骤 1: SFT (已完成)
    ↓
步骤 2: 训练奖励模型 (Reward Model)
    - 收集人类标注: 对同一问题的多个回答进行排序
    - 训练一个模型来预测"人类会给这个回答打几分"
    ↓
步骤 3: PPO 强化学习
    - 让 SFT 模型生成回答
    - 用奖励模型打分
    - 用 PPO 算法优化模型，让它生成高分回答
    - 同时加入 KL 散度约束，防止模型"跑偏"太远
```

### 4.5 DPO：RLHF 的简化平替

RLHF 流程复杂（需要训练奖励模型 + PPO），**DPO (Direct Preference Optimization)** 直接把奖励模型和 PPO 合并成一步：

```
RLHF: SFT → 训练 Reward Model → PPO 优化 (三步)
DPO:  SFT → 直接用偏好数据优化 (两步)
```

DPO 只需要**偏好对**数据：

```json
{
  "prompt": "什么是深度学习？",
  "chosen": "深度学习是机器学习的一个子领域，使用多层神经网络...",
  "rejected": "深度学习就是很深的学习，需要学很久..."
}
```

DPO 的数学直觉：直接增大 chosen 的生成概率，减小 rejected 的生成概率。

### 4.6 本章小结与学习检查

- [ ] 能说出大模型训练的三个阶段及各自的目标
- [ ] 理解预训练为什么"只预测下一个 token"就够了
- [ ] 能解释 SFT 前后模型行为的区别
- [ ] 理解 RLHF 和 DPO 分别解决什么问题

**推荐资源：**
- 📖 Hello-Agents · 第11章：Agentic-RL（SFT到GRPO）
- 📄 论文：*InstructGPT* (2022), *DPO* (2023)
- 📄 论文：*Scaling Laws for Neural Language Models* (2020)

---

## 第 5 章：推理优化技术

> 让大模型跑得更快、用更少的资源

### 5.1 为什么需要推理优化？

一个 7B 模型用 BF16 精度就需要 **14GB** 显存仅用于存放参数。加上推理过程中的 KV-Cache、激活值等，实际需要 **20GB+**。如果是 70B 模型，则需要 **140GB+**（约 2 张 A100）。

推理优化的目标：
1. **降低显存**：让更小的 GPU 也能跑大模型
2. **降低延迟**：让用户等待时间更短
3. **提升吞吐**：同时服务更多用户

### 5.2 KV-Cache：避免重复计算

#### 5.2.1 问题背景

自回归生成时，每生成一个新 token 都需要重新计算所有之前 token 的 Attention：

```
生成 "我爱学习" 的过程（不用 KV-Cache）：

生成"我": 计算 Attention([我])                    → 1 步
生成"爱": 计算 Attention([我, 爱])                → 2 步（重复算了"我"）
生成"学": 计算 Attention([我, 爱, 学])            → 3 步（重复算了"我","爱"）
生成"习": 计算 Attention([我, 爱, 学, 习])        → 4 步（重复算了"我","爱","学"）

总计算: 1+2+3+4 = 10 步，大量重复！
```

#### 5.2.2 KV-Cache 解决方案

**核心思想**：把已经计算过的 K 和 V 向量缓存起来，新 token 只需要计算自己的 Q、K、V，然后和缓存的 K、V 做 Attention。

```
使用 KV-Cache：

生成"我": 计算 Q_我,K_我,V_我, 缓存 K_我,V_我      → 1 步
生成"爱": 计算 Q_爱,K_爱,V_爱, 和缓存做Attention   → 1 步（不重复）
生成"学": 计算 Q_学,K_学,V_学, 和缓存做Attention   → 1 步（不重复）
生成"习": 计算 Q_习,K_习,V_习, 和缓存做Attention   → 1 步（不重复）

总计算: 4 步，效率提升 2.5 倍！序列越长提升越大。
```

#### 5.2.3 KV-Cache 显存估算

```
KV-Cache 显存 = 2 × L × H_kv × S × D × bytes_per_param

其中:
- 2: K 和 V 两份
- L: 层数
- H_kv: KV head 数（GQA 已经减少了）
- S: 序列长度
- D: 每个 head 的维度
- bytes_per_param: 2 (BF16) 或 1 (INT8)

例 Qwen3-8B (32 层, 8 KV heads, head_dim=128):
KV-Cache(4K上下文) = 2 × 32 × 8 × 4096 × 128 × 2 = 512MB
KV-Cache(32K上下文) = 2 × 32 × 8 × 32768 × 128 × 2 = 4GB
KV-Cache(128K上下文) = 2 × 32 × 8 × 131072 × 128 × 2 = 16GB
```

### 5.3 Flash Attention：注意力计算的工程优化

#### 5.3.1 标准 Attention 的瓶颈

标准 Attention 需要 $O(n^2)$ 的显存来存储完整的注意力矩阵。当序列长度 n=32K 时，一个 32×32K×32K 的 attention 矩阵（BF16）就需要 **64GB**！

#### 5.3.2 Flash Attention 的核心思想

Flash Attention 不会把完整的 attention 矩阵存到 GPU 的 HBM（主显存），而是分块计算，只在 SRAM（快速缓存）中处理小块数据：

```
标准 Attention:
1. 计算完整 S = QK^T (n×n 矩阵，存入 HBM)  ← 显存瓶颈！
2. P = softmax(S)
3. O = P × V

Flash Attention:
1. 把 Q, K, V 分成小块
2. 每次只处理一个小块（在 SRAM 中）
3. 用在线 softmax 技巧累积结果
4. 从不存储完整的 n×n 矩阵！
```

**效果**：显存从 O(n²) 降到 O(n)，速度还更快（减少了 HBM 读写）。

使用方式非常简单：

```python
# 方式1: Transformers 自动启用
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B-Instruct",
    attn_implementation="flash_attention_2"  # 显式启用
)

# 方式2: PyTorch 2.0+ 自带 SDPA
import torch.nn.functional as F
output = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
```

### 5.4 量化：用更少的 bit 存储参数

#### 5.4.1 量化的直觉

模型参数默认用 FP16/BF16 存储（每个参数 2 字节）。量化就是用更少的 bit 来近似表示：

```
FP16 (16 bit): 0.123456789...  精度高，显存大
INT8 (8 bit):  0.12            精度略降，显存减半
INT4 (4 bit):  0.1             精度降低，显存再减半

7B 模型的显存占用:
FP16: 14 GB
INT8:  7 GB
INT4:  3.5 GB ← 一张 RTX 4060 就能跑！
```

#### 5.4.2 主流量化方法

| 方法 | 精度 | 特点 | 适用场景 |
|------|------|------|---------|
| BitsAndBytes (NF4) | 4bit | HuggingFace 集成好，简单 | 开发/测试 |
| GPTQ | 4bit | 离线量化，推理快 | 生产部署 |
| AWQ | 4bit | 保护重要权重，效果最好 | 生产部署 |
| GGUF | 2-8bit | Ollama/llama.cpp 用，CPU 可跑 | 本地运行 |

#### 5.4.3 量化代码示例

```python
"""用 bitsandbytes 加载 4bit 量化模型"""
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# 4bit 量化配置
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",       # NormalFloat4 量化
    bnb_4bit_compute_dtype="bfloat16", # 计算时用 bf16
    bnb_4bit_use_double_quant=True,   # 双重量化进一步压缩
)

# 加载量化模型
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B-Instruct",
    quantization_config=quantization_config,
    device_map="auto",
)

# 现在 8B 模型只需要约 5GB 显存！
```

### 5.5 Speculative Decoding：投机解码

自回归生成的瓶颈在于：每次只生成 1 个 token，GPU 大部分时间在等内存读写（memory-bound）。

**投机解码的思路**：用一个小模型（草稿模型）快速生成多个 token，然后让大模型一次性验证：

```
传统解码（大模型一个个生成）：
大模型: token1 → token2 → token3 → token4 → ...  (慢)

投机解码：
小模型快速草拟: token1, token2, token3, token4, token5  (快)
大模型一次验证: ✓ token1, ✓ token2, ✗ token3 (重新生成)  (快)

如果小模型准确率高，整体速度提升 2-3 倍！
```

### 5.6 推理优化技术总结

| 技术 | 优化目标 | 效果 | 复杂度 |
|------|---------|------|--------|
| KV-Cache | 减少重复计算 | 必用，效果显著 | 低（框架自动） |
| Flash Attention | 减少显存+加速 | 显存 O(n²)→O(n) | 低（一行代码） |
| GQA | 减少 KV-Cache | 减少 4-8 倍 | 低（模型层面） |
| 量化 (INT4) | 减少显存 | 减少 4 倍 | 低 |
| Continuous Batching | 提升吞吐 | 提升 2-10 倍 | 中（部署框架） |
| Speculative Decoding | 降低延迟 | 加速 2-3 倍 | 中 |
| 模型蒸馏 | 全面优化 | 小模型逼近大模型 | 高 |

### 5.7 本章小结与学习检查

- [ ] 能解释 KV-Cache 的原理和为什么能加速
- [ ] 知道 Flash Attention 解决什么问题
- [ ] 理解量化的基本概念（FP16 → INT4）
- [ ] 能估算一个模型需要多少显存

**推荐资源：**
- 📄 论文：*FlashAttention* (2022), *FlashAttention-2* (2023)
- 🔗 [vLLM 原理解析](https://docs.vllm.ai/en/latest/)
- 🔗 [HuggingFace Quantization 指南](https://huggingface.co/docs/transformers/quantization)

---

## 第一部分总结

恭喜你完成了基础理论篇！此时你应该对以下内容有了清晰的认知：

1. **大模型是什么** — 一个超大规模的 next-token 预测器
2. **Transformer 怎么工作** — Self-Attention 让每个 token 都能看到所有其他 token
3. **现代模型有哪些改进** — RoPE、GQA、MoE、SwiGLU 各有什么用
4. **模型是怎么训练的** — 预训练 → SFT → RLHF/DPO 三阶段
5. **推理优化怎么做** — KV-Cache、Flash Attention、量化等技术

**下一步：** 进入 [第二部分：工程开发篇](./part2_engineering.md)，学习如何把这些理论知识转化为可运行的工程系统。

---

*参考资料：[Hello-Agents](https://github.com/datawhalechina/hello-agents) 第2-3章*
