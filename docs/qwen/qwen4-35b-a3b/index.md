# Qwen4-35B-A3B

Qwen4 的首个开放权重型号，2026-12-04 公开。文本主干沿用 [Qwen3.8-Flash-Next](/qwen/qwen3.8-flash-next/) 验证的 Gated DeltaNet、Qwen Sparse Attention（QSA）和四路门控残差，缩到 35B 主干，并保留 n-gram PLE 和 MTP。输入支持文本、图像和视频。

## 规格总览

结构参数来自[发布版配置]与[官方模型卡]。模型卡将主干、n-gram 表和 MTP 分开计数。

| 项 | 值 |
| --- | --- |
| 模型类 | `Qwen4MoeForConditionalGeneration`（`qwen4_moe`） |
| 参数 | 主干 35B / 约 3B 激活，另有约 20B n-gram 表与 2B MTP |
| 文本层型 | 40 层，10 组 ×（3 层 Gated DeltaNet + 1 层 QSA），每层后接 MoE |
| Hidden / 词表 | 2048 / 248320 |
| Gated DeltaNet | Q/K 16 头、V 32 头，head dimension 128，卷积核 4 |
| QSA | Q 16 / KV 2 头，head dimension 256，RoPE 64 维 |
| Indexer | MQA，Q 4 / K 1 头 × 128 维，每 4 个 token 一块，预算 512 块 |
| MoE | 256 路由专家 Top-8 + 1 共享专家，专家 intermediate 512 |
| 门控残差 | 4 条 2048 维残差流，门控低秩瓶颈 256 |
| n-gram PLE | 10M 基础词表尺寸，bigram、trigram 各 8 个哈希头，`ple_layer_ids: [2]` |
| 视觉编码器 | 27 层 ViT，16×16 patch，空间 2×2 合并后投影到 2048 维 |
| 上下文 / MTP | 1,048,576 token / 1 层 |
| 权重 | BF16 **113.6 GB**（33 个分片），FP8 **60.2 GB**（33 个分片） |
| 许可证 | Apache-2.0 |

## 整体结构

```mermaid
flowchart TD
    text["文本 token"] --> input["统一输入序列 · hidden 2048"]
    vision["图像 / 视频"] --> encoder["ViT + 空间合并 + 投影"]
    encoder --> input
    input --> residual["初始化 4 条残差流"]
    residual --> gdn
    subgraph decoder["文本主干 · 以下四层重复 10 组"]
        direction TB
        gdn["Gated DeltaNet → MoE · 3 层"] --> qsa["QSA → MoE · 1 层"]
    end
    ngram["bigram / trigram 哈希查表"] --> ple["PLE：门控 + 短卷积<br/>在配置指定层注入"]
    ple --> gdn
    qsa --> lm["残差流读出 → LM Head"]
    qsa -.-> mtp["1 层 MTP"]
```

## Attention 与残差

- **Gated DeltaNet** 在 30 层递推固定大小状态。其状态开销按序列计，随上下文线性增长的主 K/V 来自 10 层 QSA。
- **QSA** 先用 4 个 query head 和 1 个共享 key head 为每 4 个 token 一块打分，再让主注意力读取选中的原始 K/V。完整块最多选 512 个，序列末尾未满的一块最多再提供 3 个 token。[Hugging Face 架构解读]
- **KV Cache 核算**按 BF16，仅 10 层 QSA 的主 K/V 为 `10 × 2(K/V) × 2(KV heads) × 256 × 2 B = 20 KiB/token`。部署总量还需计入 QSA 索引缓存、Gated DeltaNet 状态和卷积状态。
- **Gated Residual** 在每个 Attention 或 MoE 子层前对四路残差做依赖输入的门控读出。子层输出再经独立写门加回四条流。PLE 在配置指定层注入，每个 token 查询 8 个 bigram 和 8 个 trigram 向量，再经门控与短卷积融合。[Hugging Face 架构解读]

## 与 Qwen3.8-Flash-Next 对比

| 维度 | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| 文本主干 | 125B / 6B 激活，48 层 | 35B / 约 3B 激活，40 层 |
| Attention | 36 GDN + 12 QSA | 30 GDN + 10 QSA |
| QSA 预算 | 512 块 × 4 token | 512 块 × 4 token |
| 专家 | 512 Top-10 + 1 共享 | 256 Top-8 + 1 共享 |
| n-gram 表 | 51B | 约 20B |
| 许可证 | qwen-community-1.0 | Apache-2.0 |

## 原始资料

- [官方模型卡] · [Hugging Face 架构解读]
- [发布版配置] · [官方 FP8 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
- 本地配置快照 `data/models/raw/qwen4-35b-a3b.json`。权重体积为官方仓库 safetensors 文件字节数之和，记录在 `data/models/weight_sizes.json`。

[官方模型卡]: https://huggingface.co/Qwen/Qwen4-35B-A3B
[Hugging Face 架构解读]: https://huggingface.co/blog/qwen4
[发布版配置]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json
