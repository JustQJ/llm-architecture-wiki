# Hunyuan 架构总览

腾讯混元语言模型主线从 Hunyuan-Large、Hy3 的 GQA 转向 Hy4 的 Gated MLA + DSA + iHC。11 月开放权重的 **Hy4 正式版**加入视觉编码器和 DFly2，**Hy4 flash** 再引入 IndexPool 与滑窗混排、LatentMoE 和 Engram。两款均支持 1M 上下文，采用 Tencent Hy License。

## 系列与演进

| 系列 | 发布 | 说明 | 架构要点 |
| --- | --- | --- | --- |
| Tencent-Hunyuan-Large | 2024-10（HF）/ 2024-11 发布 | 389B A52B | 首个开源 MoE 旗舰之一；**GQA + CLA 跨层 KV 共享**；28K 上下文（RoPE 扩展 128K）；每 token 1 shared + 1 routed |
| Hunyuan-A13B | 2025-06 | 80B A13B | 细粒度 MoE，GQA，原生 256K；fast / slow thinking 双模 |
| Hunyuan 0.5B / 1.8B / 4B / 7B | 2025-07 | Dense 家族 | 标准 Dense Transformer（Instruct / Pretrain / 量化版） |
| Hunyuan-MT-7B | 2025-08 | 翻译特化 | Dense |
| [Hy3](/hunyuan/hy3/) | 2026-07（Preview 2026-04） | **295B A21B**（+MTP 3.8B） | **末代 GQA 旗舰**：64Q/8KV + QK-Norm，192+1 专家 Top-8（sigmoid + bias），256K，KV 320 KiB/token |
| [Hy4-preview](/hunyuan/hy4-preview/) | 2026-08（HF）/ 2026-09（官网） | 770B A49B（+MTP 10B） | **Gated MLA + DSA**（top-2048 + IndexCache 跨层索引复用）+ 256+1 专家 + iHC 残差 + 1M 上下文 |
| Hy 生态衍生 | 2026-07~10 | Hy-MT2 / Memory / SimulMT / Nomas（30B-A3B 级） | 翻译 / 长期记忆写入 / 同传等专用模型，独立产品线 |
| [Hy4](/hunyuan/hy4/) | 2026-11-04 发布，11-20 开放权重 | 文本主干 770B A49B | 延续预览版文本主干，加入视觉编码器，投机解码改为五层 DFly2 |
| [Hy4 flash](/hunyuan/hy4-flash/) | 2026-11-16 发布，11-18 宣布开放权重 | 模型卡约 220B（含 Engram），约 12B 激活 | 12 层 IndexPool + 30 层 SWA，512 路由专家 Top-16 + 1 共享，Engram 与 DFly2 |
| [Hy4.1 flash](/hunyuan/hy4.1-flash/) | 当前开放权重版本 | 220B，约 12B 激活 | Hy4 flash 主干 + Hy4.1 后训练更新，完整拆解 iHC、混合 Attention、LatentMoE、Engram 与 DFly2.1 |

> 视觉 / 视频 / 3D 线（HunyuanVideo、HunyuanImage、Hunyuan3D 等）不在本库收录范围。

## 架构特征速览

- **Attention**：Hy3 使用 GQA。Hy4 正式版与预览版都采用 Gated MLA + DSA，第 0、1 层计算索引，此后每隔 4 层计算一次，其他层复用。Hy4 flash 在 12 层做长程稀疏检索，其余 30 层使用 512-token 滑窗。
- **MoE**：Hy3 为 192 路由专家 Top-8 + 1 共享，Hy4 为 256 Top-8 + 1 共享，Hy4 flash 为 LatentMoE 512 Top-16 + 1 共享。
- **残差与上下文**：Hy4 系列使用四路 iHC。上下文从 Hy3 的 256K 扩展到 Hy4 系列的 1M。
- **Hy4.1 flash**：当前开放权重版本沿用 Hy4 flash 的主干结构，页面补充了 Engram 的逐 token update、NPU Cube/Vector 映射和 DFly2.1 的 KV Share / Index Share。

## 已收录页面

- [Hy3](/hunyuan/hy3/)
- [Hy4-preview](/hunyuan/hy4-preview/)
- [Hy4](/hunyuan/hy4/)
- [Hy4 flash](/hunyuan/hy4-flash/)
- [Hy4.1 flash](/hunyuan/hy4.1-flash/)
