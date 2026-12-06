# Hunyuan Hy4

混元第四代旗舰正式版，2026-11-04 发布，11-20 开放权重。文本主干延续 [Hy4-preview](/hunyuan/hy4-preview/) 的 Gated MLA、DSA、IndexCache 和四路 iHC，正式版权重加入视觉编码器，并配套五层 DFly2 投机解码器。[腾讯发布公告] · [官方模型卡]

## 规格总览

| 项 | 值 |
| --- | --- |
| 模型类 | `HYV4VLForConditionalGeneration`（`hy_v4_vl`） |
| 参数 | 文本主干 770B / 49B 激活，另有 1.23B ViT 与 3.3B DFly2 |
| 文本层型 | 78 层，首层 Dense FFN，其余 77 层 MoE |
| Hidden / 词表 | 6144 / 120832 |
| Gated MLA | 64 Q 头，Q LoRA rank 2048，KV latent 512，Q/K 为 192 维 NoPE + 64 维 RoPE，V 为 256 维 |
| DSA | Indexer 32 头 × 128 维，top-2048，IndexCache 支持跨层复用 |
| MoE | 256 路由专家 Top-8 + 1 共享专家，专家 intermediate 2048，归一化后乘 2.827 |
| 残差 | iHC，4 条残差流 |
| 视觉编码器 | 40 层 ViT，hidden 1536，经适配器投影到 6144；支持动态分辨率 |
| 上下文 | 1,048,576 token |
| 投机解码 | 正式版 `num_nextn_predict_layers: 0`，DFly2 5 层 |
| 权重 | BF16 **1548.9 GB**，FP8 **786.3 GB**，BF16 Base **1542.3 GB** |
| 许可证 | Tencent Hy License |

## 整体结构

```mermaid
flowchart TD
    text["文本 token"] --> input["文本与视觉 token 序列"]
    image["视觉输入"] --> vit["ViT → 适配器 → hidden 6144"]
    vit --> input
    input --> dense["Layer 0：Gated MLA + DSA → Dense FFN"]
    dense --> moe["Layer 1–77：Gated MLA + DSA → MoE<br/>iHC 维护 4 条残差流"]
    moe --> head["Final RMSNorm → LM Head"]
    moe -.-> draft["DFly2 × 5 层<br/>复用目标模型 KV 和稀疏索引"]
```

## Attention 与 IndexCache

```mermaid
flowchart LR
    h["h [B, S, 6144]"] --> q["Q 低秩投影 · rank 2048"]
    h --> kv["KV 投影 · latent 512 + RoPE 64"]
    kv --> cache["主 KV Cache"]
    h --> idx["Full 层计算 Top-2048 索引"]
    idx --> positions["选择本层参与注意力的位置"]
    prev["Shared 层复用最近的 Full 层索引"] --> positions
    q --> attn["Gated MLA · 读取选中的 KV"]
    cache --> attn
    positions --> attn
```

- 78 层都使用 DSA。按 0 起始层号，`indexer_types` 在第 0 层和第 1、5、9、…、77 层为 `full`，共 21 层。其余 57 层复用前面 full 层选出的索引。
- 若推理后端按 MLA latent 缓存，BF16 主 KV 估算为 `(512 + 64) × 78 × 2 B = 87.75 KiB/token`。该值只计主 KV，DSA 索引缓存和推理框架开销另计。
- DFly2 是并行草稿模块。正式版配置为 5 层，目标 KV 与索引层为 `[61, 65, 69, 73, 77]`。草稿模块复用这些层的 KV 和稀疏选择结果。[官方模型卡]

## 与 Hy4-preview 对比

| 维度 | Hy4-preview | Hy4 正式版 |
| --- | --- | --- |
| 文本主干 | 770B / 49B 激活，78 层 | 770B / 49B 激活，78 层 |
| Attention / 残差 | Gated MLA + DSA + IndexCache / iHC | Gated MLA + DSA + IndexCache / iHC |
| 视觉输入 | 纯文本配置 | ViT 与视觉适配器 |
| 投机解码 | 1 层 MTP | 5 层 DFly2 |
| 许可证 | Apache-2.0 | Tencent Hy License |

[Hy4 flash](/hunyuan/hy4-flash/) 同样支持视觉输入，但其文本主干采用 IndexPool 稀疏层与滑窗层混排，并使用 LatentMoE 和 Engram。

## 原始资料

- [官方模型卡] · [腾讯发布公告] · [开放权重日期](https://www.ithome.com/1/029/841.htm)
- [发布版配置] · [官方代码与部署说明](https://github.com/Tencent-Hunyuan/Hy4)
- [FP8](https://huggingface.co/tencent/Hy4-FP8) · [Base](https://huggingface.co/tencent/Hy4-base) · [许可证](https://huggingface.co/tencent/Hy4/blob/main/LICENSE)
- 本地配置快照 `data/models/raw/hy4.json`。权重体积为官方仓库 safetensors 文件字节数之和，记录在 `data/models/weight_sizes.json`。

[官方模型卡]: https://huggingface.co/tencent/Hy4
[腾讯发布公告]: https://www.tencent.com/tencent-launches-hy4-joining-the-ranks-of-the-worlds-leading-open-source-ai-models/
[发布版配置]: https://huggingface.co/tencent/Hy4/blob/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d/config.json
