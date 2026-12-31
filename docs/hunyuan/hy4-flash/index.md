# Hunyuan Hy4 flash

当前开放权重迭代见 [Hunyuan Hy4.1 flash](/hunyuan/hy4.1-flash/)。本页保留 Hy4 flash 的早期模型条目，便于对照版本差异。

混元第四代轻量多模态 MoE，2026-11-16 发布，11-18 宣布开放权重。与 [Hy4 正式版](/hunyuan/hy4/) 相比，flash 用 **IndexPool 稀疏注意力 + 滑窗注意力** 把长程检索集中在少数层，并引入 **LatentMoE + Engram**。[腾讯发布公告] · [官方模型卡]

## 规格总览

| 项 | 值 |
| --- | --- |
| 模型类 | `HYV4FlashForConditionalGeneration`（`hy_v4_flash`） |
| 总参数 | 模型卡约 **220B**，分项为主干 155.5B、Engram 63.5B、ViT 0.43B、DFly2 0.85B |
| 激活参数 | 文本 11.3B，视觉 0.43B，官方公告合称约 12B |
| 文本层型 | 42 层，首层 Dense FFN，其余 41 层 LatentMoE |
| Hidden / 词表 | 3072 / 120832 |
| Attention | 12 层 IndexPool 稀疏注意力 + 30 层 SWA，窗口 512 token |
| IndexPool | 4 个 token 池化为一组，索引预算 512 组 / 2048 token |
| MoE | 512 路由专家 Top-16 + 1 共享，专家 intermediate 1536，sigmoid 路由带专家偏置 |
| 残差 | iHC，4 条残差流 |
| Engram | 在配置指定的 2、12、22、32 层注入 bigram / trigram 哈希查表特征 |
| 上下文 / DFly2 | 1,048,576 token / 5 层草稿模块 |
| 权重 | BF16 **440.5 GB**，FP8 **287.1 GB**，BF16 Base **438.8 GB** |
| 许可证 | Tencent Hy License |

腾讯开放权重公告另用 **224B** 总参口径。以上拆分以 Hugging Face 模型卡为准，约 220B 的数字也与 BF16 仓库的张量元素统计相符。[开放权重公告] · [官方模型卡]

## 整体结构

```mermaid
flowchart TD
    text["文本 token"] --> input["文本与视觉 token 序列"]
    image["图像"] --> vit["ViT → MLP 投影 · hidden 3072"]
    vit --> input
    input --> start["头两层：IndexPool 稀疏注意力<br/>首层 Dense FFN，第二层 LatentMoE"]
    start --> backbone["10 组 ×（3 层 SWA → 1 层 IndexPool）<br/>iHC × 4 条残差流"]
    ngram["Engram：bigram / trigram 哈希查表<br/>在配置指定层注入"] --> backbone
    backbone --> head["Final RMSNorm → LM Head"]
    backbone -.-> draft["5 层 DFly2<br/>复用目标模型 KV 与稀疏索引"]
```

## 混合 Attention

配置中的 `layer_types` 排列是 `2 × Sparse + 10 × (3 × SWA + 1 × Sparse)`。模型卡所说的 1:3 对应后面十个重复组，首两层也计入稀疏层。稀疏层编号按 0 起始为 0、1、5、9、…、41。

```mermaid
flowchart LR
    h["输入 h [B, S, 3072]"] --> sparse["IndexPool 层"]
    h --> window["SWA 层"]
    sparse --> pool["每 4 个 token 做 gated pooling"]
    pool --> select["选最多 512 组 · 预算 2048 token"]
    select --> mla["Gated MLA · 读取选中位置的 KV"]
    window --> local["512-token 窗口 · 仅访问局部 KV"]
```

稀疏层负责在长上下文中检索，滑窗层只读取邻近位置。该版本配置打开压缩索引并跳过细粒度重筛选（`compressed_indexer_skip_fine_select: true`）。DFly2 从第 25、29、33、37、41 层复用 KV 和稀疏索引。[发布版配置] · [官方模型卡]

## LatentMoE 与 Engram

- **LatentMoE** 把路由专家的计算放在较低维的潜在空间。每个 token 走 16 个路由专家和 1 个共享专家，路由概率归一化后乘配置中的 `3.998`。[官方模型卡] · [发布版配置]
- **Engram** 通过多头哈希查询 bigram 与 trigram 表，给指定的四层补充词组特征。它在模型卡口径下占约 63.5B 参数，与文本主干及草稿模块分别计数。[官方模型卡]

## 原始资料

- [官方模型卡] · [腾讯发布公告] · [开放权重公告]
- [发布版配置] · [官方代码与部署说明](https://github.com/Tencent-Hunyuan/Hy4-flash)
- [FP8](https://huggingface.co/tencent/Hy4-flash-FP8) · [Base](https://huggingface.co/tencent/Hy4-flash-base) · [许可证](https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE)
- 本地配置快照 `data/models/raw/hy4-flash.json`。权重体积为官方仓库 safetensors 文件字节数之和，记录在 `data/models/weight_sizes.json`。

[官方模型卡]: https://huggingface.co/tencent/Hy4-flash
[腾讯发布公告]: https://www.tencent.com/zh-cn/tencent-launches-hy4-flash-to-power-high-speed-cost-efficient-ai-deployment-for-everyday-workflows/
[开放权重公告]: https://x.com/TencentHunyuan/status/2122912575302119554
[发布版配置]: https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/config.json
