# Hunyuan Hy4.1 flash

腾讯当前公开的 Hy4.1 flash 是一个约 **220B** 参数的多模态 MoE 模型，文本侧每个 token 约激活 11.3B 参数，视觉侧另有约 0.43B 激活参数。它支持 1M 上下文，语言主干 42 层，保留 Hy4 flash 的混合注意力、LatentMoE、iHC 和 Engram 设计，并将草稿模块升级为 DFly2.1。[官方模型卡]

## 版本边界

仓库里的 [Hy4 flash](/hunyuan/hy4-flash/) 页面保留早期模型条目。这个页面对应当前的 `tencent/Hy4.1-flash` 权重和发布说明。公开配置显示两者的语言主干字段基本一致，Hy4.1 的主要差异体现在后训练版本、发布仓库和 DFly2.1 配置。这里把计算结构单独展开，避免把 Hy4 flash 与 Hy4.1 flash 混成一个版本。

当前页面对应的本地配置快照是 `data/models/raw/hy4.1-flash.json`。权重清单记录了官方仓库 132 个 safetensors 文件，合计约 440.5 GB。

官方发布列表同时包含 [`Hy4.1-flash-INT4`](https://huggingface.co/tencent/Hy4.1-flash-INT4)。本页以 BF16 `tencent/Hy4.1-flash` 为结构基准，量化版本沿用同一语言架构。

## 规格总览

| 项 | Hy4.1 flash |
| --- | --- |
| Hugging Face | [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) |
| 模型类 | `HYV4FlashForConditionalGeneration` |
| 总参数 | 220B |
| Engram | 约 63.5B 参数，官方表格写作 63.4B |
| 激活参数 | 文本约 11.3B，视觉约 0.43B |
| 语言主干 | 42 层，Layer 0 为 Dense FFN，Layer 1–41 为 LatentMoE |
| Hidden / 词表 | 3072 / 120832 |
| 残差 | iHC，4 条残差流 |
| Attention | 12 层 IndexPool 稀疏 MLA + 30 层 512-token SWA |
| Sparse 预算 | 最多 512 个 4-token group，共 2048 个 token |
| MoE | 512 路由专家 Top-16 + 1 共享专家 |
| MoE latent | 1536 维 |
| Engram | bigram + trigram，4 个注入层 |
| 视觉编码器 | 27 层，hidden 1152，MLP 投影到 3072 |
| 草稿模块 | 5 层 DFly2.1，复用目标 KV 和稀疏索引 |
| 上下文 | 1,048,576 token |
| 许可证 | Tencent Hy License |

## 端到端结构

```mermaid
flowchart TD
    text["文本 token [B,S]"] --> embed["Token embedding [B,S,3072]"]
    image["图像 / 视频"] --> vit["ViT 27 层 → MLP projector"]
    vit --> embed
    embed --> streams["复制到 4 条 iHC residual streams\n[B,S,4,3072]"]
    streams --> blocks["42 层 decoder blocks"]
    engram["Engram\n只在 zero-based 1,11,21,31 注入"] --> blocks
    blocks --> collapse["hc_head\n4 streams → hidden"]
    collapse --> norm["Final RMSNorm"]
    norm --> lm["FP32 LM head"]
    blocks -.-> draft["DFly2.1 × 5\n复用 KV 与 sparse index"]
```

每个 decoder block 的顺序可以简化成：

```text
Engram（可选）
  → iHC collapse
  → Attention
  → iHC expand
  → iHC collapse
  → Dense FFN 或 LatentMoE
  → iHC expand
```

## 模块一：四路 iHC residual streams

### 四路从哪里来

Embedding 先得到一个 3072 维 token 表示，然后复制到 4 条残差流。四路不是 4 个 token，也不是 4 份独立词表。它们共享当前 token 的位置和主干输入，iHC 用可学习的混合系数决定每个子层读取哪些流，以及子层输出写回哪些流。

```text
streams: [B, S, 4, 3072]
flat:    [B, S, 12288]
```

### 子层前的 collapse

对一个子层，iHC 根据 `flat` 生成 4 个读取系数：

```text
pre: [B, S, 4]
```

然后把 4 条流合成普通 hidden：

```python
collapsed = (pre.unsqueeze(-1) * streams).sum(dim=2)
# streams   [B,S,4,3072]
# pre       [B,S,4]
# collapsed [B,S,3072]
```

Attention 或 FFN 只接收这个 `[B,S,3072]` 的 collapsed hidden。

### 子层后的 expand

子层输出仍然是 `[B,S,3072]`。iHC 生成 4 个写回系数，将同一个子层输出写回四路，并保留各自原来的 stream：

```python
streams_out = streams + post.unsqueeze(-1) * sublayer_out.unsqueeze(2)
# post          [B,S,4]
# sublayer_out  [B,S,3072]
# streams_out   [B,S,4,3072]
```

因此 iHC 的核心作用是：

```text
4 路状态 → 加权合并 → 执行一个 Attention / FFN → 加权写回 4 路
```

## 模块二：IndexPool 稀疏 MLA 与 SWA

### 层型排列

配置的层型是：

```text
2 × Sparse
10 × (3 × SWA → 1 × Sparse)
```

所以总计：

```text
12 层 IndexPool Sparse Attention
30 层 Sliding-Window Attention
```

zero-based sparse 层编号是：

```text
0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41
```

### IndexPool Sparse Attention

```mermaid
flowchart LR
    h["hidden [B,S,3072]"] --> q["MLA query projection\nq_lora_rank=1024"]
    h --> pool["每 4 个 token 做 gated pooling"]
    pool --> groups["compressed keys\n每组代表 4 个 token"]
    q --> score["group-level score"]
    groups --> score
    score --> topk["选最多 512 组\n最多 2048 token"]
    topk --> sparse["Gated MLA\n读取选中 KV"]
```

它先把相邻 4 个 token 压成一个索引 group，再按 group 选择长上下文位置。Attention 阶段最终读取选中 group 覆盖的 token。配置里的 `compressed_indexer_skip_fine_select=true` 表示跳过额外的细粒度重筛选。

Sparse 层的关键 shape：

```text
query latent     [B,S,1024]
KV latent        [B,S,512]
QK head dim      192 NoPE + 64 RoPE
V head dim       256
index head       16 × 128
selected tokens  最多 2048
```

### Sliding-Window Attention

SWA 使用 512-token 因果窗口。每个位置只读取自己和之前 511 个位置的 KV：

```text
window = 512
read positions = [t-511, ..., t]
```

SWA 使用 64 个 attention heads，Sparse 层使用 32 个 heads。两类层共用 MLA 的低秩结构，但 head 数、RoPE base 和局部访问范围不同。

### 这两种 Attention 的边界

```text
IndexPool 负责长程检索
SWA       负责局部连续依赖
iHC       负责跨子层的四路状态流动
```

IndexPool 的稀疏选择只决定 Attention 读取哪些 KV。它不会改变 Engram 的 n-gram 查表地址，也不会替代 iHC 的 stream 更新。

## 模块三：LatentMoE

```mermaid
flowchart LR
    h["collapsed hidden\n[B,S,3072]"] --> router["sigmoid router"]
    router --> select["512 routed experts\nTop-16"]
    h --> down["project to latent\n[B,S,1536]"]
    down --> experts["selected routed experts\nlatent computation"]
    h --> shared["1 shared expert"]
    experts --> up["project back\n[B,S,3072]"]
    shared --> merge["shared + routed merge"]
    up --> merge
    merge --> out["MLP output [B,S,3072]"]
```

MoE 路由发生在 3072 维 hidden 上。路由后的专家计算使用 1536 维 latent 空间：

```text
router input          [B,S,3072]
latent expert input   [B,S,1536]
active routed expert  16 / 512
shared expert         1
latent output         [B,S,1536]
projected output      [B,S,3072]
```

首层是 Dense FFN，后面的 41 层使用 LatentMoE。共享专家始终参与当前 token，路由专家由 Top-16 选择。

## 模块四：Engram n-gram memory

Engram 在四个 zero-based block 注入：

```text
zero-based block: 1, 11, 21, 31
config layer ids: 2, 12, 22, 32
```

它发生在对应 block 的 Attention 之前，输出直接加到四条 stream 上。

### 查表形状

```text
bigram heads   8
trigram heads  8
总 heads       16
每个 head      96 维
每种 n-gram    8 × 96 = 768 维
拼接 memory    16 × 96 = 1536 维
```

```mermaid
flowchart LR
    ids["input_ids\n[B,S]"] --> map["frozen token map\ncompressed ids"]
    map --> ng["bigram / trigram\n[B,S,3]"]
    ng --> hash["16 hash heads\nrow ids [B,S,16]"]
    hash --> table["lookup table\n[B,S,16,96]"]
    table --> norm["16 independent RMSNorm"]
    norm --> mem["concat memory\n[B,S,1536]"]
    mem --> proj["value_proj + 4 key_projs"]
    streams["streams [B,S,4,3072]"] --> query["4 query RMSNorm"]
    proj --> gate["4 scalar gates"]
    query --> gate
    proj --> value["shared normalized value"]
    gate --> update["update [B,S,4,3072]"]
    value --> update
    update --> add["streams + update"]
```

### 逐 token 的公式

对位置 `t`：

```text
e_t = concat(16 个查表行)
    shape [1536]

value_t = value_proj(e_t)
        shape [3072]

key_t,c = key_proj[c](e_t)
        shape [3072]

query_t,c = RMSNorm(stream_t,c)
          shape [3072]
```

每一路的 gate 是一个 3072 维点积归约：

```python
u = (key * query).sum(dim=-1) / sqrt(3072)
# key   [B,S,3072]
# query [B,S,3072]
# u     [B,S]
```

Hy4.1 的门控可以写成：

```python
gate = sigmoid(sign(u) * sqrt(max(abs(u), 1e-6)))
# gate [B,S,1]
```

共享 value 经过 RMSNorm 和 `unified_pre_gamma` 后，四路 update 是：

```python
main = unified_pre_gamma * RMSNormNoAffine(value)
# main [B,S,3072]

delta_c = (gate_c + unified_per_hc_scales[c]) * main
# gate_c                  [B,S,1]
# unified_per_hc_scales[c] [3072]
# delta_c                 [B,S,3072]
```

四路堆叠后：

```python
update = torch.stack([delta_0, delta_1, delta_2, delta_3], dim=2)
# update [B,S,4,3072]

streams = streams + update
# streams [B,S,4,3072]
```

### Engram 参数与数据量

官方配置中每个 hash head 约 10.3M 个桶。四个表的行数约为：

```text
164,994,380
164,999,008
165,004,086
165,008,942
```

每行 96 个 BF16 元素，因此：

```text
每层表约 15.84B 参数
每层 BF16 表约 31.68 GB
四层表约 126.72 GB
```

一个 token 在一个 Engram 层读取：

```text
16 × 96 = 1536 个 BF16
约 3072 bytes 的查表 payload
```

### Engram 的前向计算量

只计算线性层和四个 gate 点积时：

```text
1 个 value projection: 1536 × 3072
4 个 key projection:   4 × 1536 × 3072
4 个 gate dot:         4 × 3072
```

合计约：

```text
23,605,248 MAC / token / Engram layer
```

RMSNorm、hash、sigmoid、广播乘法和内存访问另计。四个 Engram 层的主项约为 94.42M MAC/token。

### NPU 上的计算落点

| Engram 子步骤 | 主要 shape | 更适合的单元 |
| --- | --- | --- |
| `value_proj` | `[B*S,1536] × [1536,3072]` | Cube |
| `key_proj` | 4 个 `[B*S,1536] × [1536,3072]` | Cube |
| `key * query` | `[B,S,3072]` | Vector |
| `sum(dim=-1)` | `[B,S]` | Vector reduction |
| `sqrt / sigmoid` | `[B,S]` | Vector |
| `delta + streams` | `[B,S,4,3072]` | Vector |
| hash / gather | `[B,S,16]` row ids | gather / memory path |

`u` 可以写成 `1×3072` 与 `3072×1` 的矩阵乘法，但这个 `M=N=1` 的形状不适合单独喂给 Cube。实际实现通常让大投影走 Cube，点积、归约和 update 走 Vector。

## 模块五：DFly2.1 speculative decoding

DFly2.1 是 5 层草稿模块。它和普通独立 drafter 的区别在于：

```text
共享目标模型 KV cache
共享 compressed indexer 的 sparse positions
不维护第二份完整 KV cache
每个 draft token 最多读取约 2048 个 sparse keys
```

```mermaid
flowchart LR
    target["Hy4.1 target block"] --> kv["target KV cache"]
    target --> idx["target compressed indexer"]
    kv --> draft["DFly2.1 5-layer drafter"]
    idx --> draft
    draft --> candidates["draft candidates"]
    candidates --> verify["target model verify"]
```

官方模型卡把这种设计概括为 **KV Share + Index Share**。因此 DFly2.1 的额外 KV memory 近似为零，长上下文下草稿 Attention 的读取预算保持在约 2K keys。[官方模型卡]

## 一页看懂

```text
iHC
  维护 4 条 residual streams

IndexPool Sparse
  每 4 token 形成 group
  最多选 512 groups / 2048 tokens

SWA
  每个位置只看最近 512 tokens

LatentMoE
  512 routed experts
  Top-16 + 1 shared
  expert 计算在 1536 latent 维

Engram
  bigram + trigram
  16 个 hash heads
  16 × 96 → 1536 memory
  4 个 scalar gate 对应 4 条 stream
  输出 [B,S,4,3072]

DFly2.1
  5 层草稿模块
  共享 target KV 和 sparse index
```

## 原始资料与本地数据

- [Hy4.1 flash 官方模型卡](https://huggingface.co/tencent/Hy4.1-flash)
- [Hy4.1 flash 官方配置](https://huggingface.co/tencent/Hy4.1-flash/blob/main/config.json)
- [Tencent Hy4-flash GitHub](https://github.com/Tencent-Hunyuan/Hy4-flash)
- [Hugging Face Transformers Hy4-flash PR #50903](https://github.com/huggingface/transformers/pull/50903)
- [NVIDIA NeMo Hy4-flash model flow](https://docs.nvidia.com/nemo/automodel/latest/nemo-automodel/nemo_automodel/components/models/hy_v4_flash/model)
- [NVIDIA NeMo Engram API](https://docs.nvidia.com/nemo/automodel/latest/nemo-automodel/nemo_automodel/components/models/hy_v4_flash/engram)
- 本地配置快照 `data/models/raw/hy4.1-flash.json`
- 本地权重体积 `data/models/weight_sizes.json` 中的 `hy4.1-flash`

[官方模型卡]: https://huggingface.co/tencent/Hy4.1-flash
