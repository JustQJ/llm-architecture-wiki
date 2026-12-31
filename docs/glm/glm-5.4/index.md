# GLM-5.4

`GLM-5 系列 · Loop Transformer · MoE + MLA/DSA · 754B 总参数 · 1M 上下文 · 多模态`

GLM-5.4 是智谱（Z.ai）首次公开的 **Loop Transformer** 旗舰模型。它保留 GLM-5 系列的稀疏注意力和 MLA 压缩 KV 设计，把中间的 28 个 decoder layer 作为共享参数块执行两次。模型因此增加了计算深度，参数文件仍然只有一套 28 层参数。官方把这条路线称为 **Generalized Coding**，能力范围从软件工程扩展到视频、游戏、3D 建模和机械设计。

## 规格总览

以下结构字段取自官方 Hugging Face `config.json` 的本地快照 `data/models/raw/glm-5.4.json`。总参数量取 Hugging Face 官方模型页标注的 754B，配置文件本身没有 `num_parameters` 字段。

| 项 | 值 |
| --- | --- |
| 模型类 | `GlmLoopForConditionalGeneration`（`model_type: glm_loop`） |
| 文本模型类 | `glm_loop_text` |
| 总参数 | 754B（官方模型页口径） |
| 激活参数 | 官方配置未单独公布 |
| 物理 decoder layer | 78 层 = 26 Prelude + 28 Loop + 24 Coda |
| 实际层执行次数 | 106 次 = 26 + 28 × 2 + 24 |
| Hidden / 词表 | 6144 / 154880 |
| Attention | MLA + DSA，64 heads，`kv_lora_rank 512`，`qk_rope_head_dim 64`，`qk_nope_head_dim 192`，`v_head_dim 256` |
| DSA indexer | 32 heads × 128，`index_topk 2048`，21 个 full indexer + 57 个 shared indexer |
| MoE | 256 路由专家 + 1 共享专家，Top-8，前 3 层 Dense |
| 上下文 | 1,048,576 tokens（1M） |
| 最大输出 | 128K tokens（API 文档口径） |
| 视觉塔 | 24 层 ViT，hidden 1024，448 输入，patch 14，输出投影到 6144 |
| MTP | 1 层 `num_nextn_predict_layers` |
| 量化配置 | 主仓 MXFP8，`e4m3` 权重，`ue8m0` scale，weight block `[1, 32]`，dynamic activation |
| 权重体积 | MXFP8 主仓 780.2 GB；BF16 版 1508.0 GB；FP8 版 756.9 GB |
| License | Hugging Face 标记为 `other`，详见官方仓库 LICENSE |

## 总体结构

```mermaid
flowchart LR
    inp["文本 / 图像 / 视频输入"] --> pre["Prelude\n26 个物理层"]
    pre --> loop1["Loop pass 1\n28 层共享参数\nper-token gate"]
    loop1 --> loop2["Loop pass 2\n复用同一组 28 层\nper-token gate"]
    loop2 --> coda["Coda\n24 个物理层"]
    coda --> head["LM head\n文本输出"]
```

`loop_cycles = 2`、`loop_layers = 28`、`loop_prelude_layers = 26`、`loop_coda_layers = 24` 是配置中的四个关键字段。参数共享发生在两次 loop pass 之间，所以 78 个物理层会产生 106 次层执行。第二次 pass 不是复制一套新权重，而是重新运行同一组 28 层，对第一遍的隐藏状态继续细化。

## 端到端计算流图

下面的主图把官方 `GlmLoopForConditionalGeneration` 推理路径展开到输入、视觉塔、文本 decoder、Loop cache 和输出头。矩形框表示张量或计算模块，虚线表示第二次 Loop 对第一次结果的复用。

```mermaid
flowchart TD
    IN["输入\n文本 / 图像 / 视频"] --> PROC["Processor / tokenizer\ninput_ids\npixel_values\nimage_grid_thw / video_grid_thw"]
    PROC --> HAS_MM{"存在图像或视频 token？"}

    HAS_MM -- "否" --> EMB["Text embedding\n[B, S, 6144]"]
    HAS_MM -- "是" --> PATCH["Patchify\npatch=14\ntemporal_patch=2"]
    PATCH --> VIT["Vision tower\n24 × ViT block\nhidden=1024\n16 heads"]
    VIT --> MERGE["Spatial merge + projector\n448 input\nmerge=2\n1024 → 6144"]
    MERGE --> SCATTER["Scatter multimodal features\n将 image/video features 写回文本流"]
    EMB --> SCATTER
    SCATTER --> H0["h₀\n[B, S, 6144]"]

    subgraph PRE["Prelude · 26 个物理层"]
        H0 --> P_DENSE["L0–L2\nDense SwiGLU\n6144 → 12288 → 6144"]
        P_DENSE --> P_MOE["L3–L25\n23 个 sparse MoE decoder layer"]
    end

    P_MOE --> LOOP_IN["x₀\n进入共享 Loop block"]

    subgraph LOOP["Loop Transformer · 同一套 28 层参数执行两次"]
        LOOP_IN --> BETA0["cycle 0 gate\nrms_norm(x₀) → sigmoid(linear) → β₀"]
        BETA0 --> PASS0["Pass 0\n28 × decoder layer\n产生 hidden、Top-K₀、KV₀"]
        PASS0 --> SAVE["保存 cycle 0 状态\n每层 Top-K₀ + compressed KV₀"]
        SAVE --> MIX0["渐进式残差更新\nx₁ = x₀ + β₀ × (f₀(x₀) − x₀)"]
        MIX0 --> BETA1["cycle 1 gate\nrms_norm(x₁) → sigmoid(linear) → β₁"]
        BETA1 --> PASS1["Pass 1\n重新执行同一套 28 层参数"]
        SAVE -. "复用第一次 Top-K 和 prefix KV" .-> PASS1
        PASS1 --> LOCAL["Hybrid KV\n追加第二遍 128-token sliding window KV₁"]
        LOCAL --> MIX1["渐进式残差更新\nx₂ = x₁ + β₁ × (f₁(x₁) − x₁)"]
    end

    MIX1 --> CODA["Coda · L54–L77\n24 个物理层\n恢复 IndexShare 链"]
    CODA --> NORM["Final RMSNorm"]
    NORM --> LM["Untied LM head\n6144 → vocab 154880"]
    LM --> LOGITS["next-token logits\n采样 / greedy / tool output"]
    LM -. "config 声明 num_nextn_predict_layers=1\nTransformers 主 forward 不在此处展开 MTP" .-> MTP["可选 MTP / nextn predictor"]

    classDef io fill:#eef6ff,stroke:#3778c2,color:#111
    classDef loop fill:#fff4d6,stroke:#c88719,color:#111
    classDef cache fill:#eaf8ee,stroke:#3a8f55,color:#111
    class IN,PROC,LOGITS io
    class LOOP_IN,BETA0,PASS0,SAVE,MIX0,BETA1,PASS1,LOCAL,MIX1 loop
    class SAVE,LOCAL cache
```

主图中的 `f₀` 和 `f₁` 都展开为同一个 decoder layer 结构。两次 pass 的输入不同，因此 MoE router 可以在两次访问中重新选择专家。第二次 pass 读取第一次 pass 的稀疏 Top-K 和 prefix KV，再把自己的 128-token 局部 KV 拼接进 attention 的第二个 bank。

### 单个 decoder layer 的展开

```mermaid
flowchart LR
    H["输入 hidden h\n[B, S, 6144]"] --> IN_NORM["input RMSNorm"]

    IN_NORM --> QA["Q path\nq_a: 6144 → 2048\nq_a_layernorm\nq_b: 2048 → 64×256"]
    QA --> QROPE["Q split\nq_nope=192\nq_rope=64 + interleaved RoPE"]

    IN_NORM --> KVA["KV path\nkv_a: 6144 → 512+64\nkv_a_layernorm"]
    KVA --> KVCACHE["写入 compressed KV cache\nlatent=512 + rope=64"]
    KVCACHE --> KEXPAND["MLA expand\nlatent KV → per-head K/V\n按 64 heads 计算"]

    IN_NORM --> IQ["DSA indexer query\nq_resid → 32×128"]
    IN_NORM --> IK["DSA indexer key\nhidden → 128"]
    IQ --> SCORE["FP32 index score\nReLU / weighted heads"]
    IK --> SCORE
    SCORE --> TOPK["Top-K selection\n最多 2048 个 token"]
    TOPK --> SELECT["按 Top-K 取稀疏 KV\nshared layer 复用上一个 full indexer"]
    KEXPAND --> SELECT
    QROPE --> ATT["MLA attention\nqk_head_dim=256\nsoftmax over sparse + local banks"]
    SELECT --> ATT
    ATT --> OPROJ["O projection\nattention output"]
    OPROJ --> R1["Residual add\nh + attention"]

    R1 --> POST_NORM["post-attention RMSNorm"]
    POST_NORM --> MLP_KIND{"MLP 类型"}
    MLP_KIND -- "Prelude 前 3 层" --> DENSE["Dense SwiGLU\n6144 → 12288 → 6144"]
    MLP_KIND -- "其余 75 层" --> ROUTER["MoE router\nsigmoid + noaux_tc\nFP32"]
    ROUTER --> ROUTE["Top-8 / 256 routed experts\nweight normalize"]
    ROUTE --> EXPERTS["8 × SwiGLU expert\n6144 → 2048 → 6144"]
    POST_NORM --> SHARED["1 × shared expert\n6144 → 2048 → 6144"]
    EXPERTS --> MOE_SUM["routed weighted sum\n+ shared expert\n× 2.5"]
    SHARED --> MOE_SUM
    DENSE --> R2["Residual add\nattention output + MLP output"]
    MOE_SUM --> R2
    R2 --> OUT["输出 hidden\n进入下一层"]
```

单层图里有两条并行的压缩路径。MLA 把主 K/V 压到 512 维 latent 加 64 维 RoPE 分量，DSA indexer 用独立的 32 × 128 轻量分支生成 Top-K 位置。`full` 层运行 indexer，`shared` 层只拿上一个 full 层的选择结果。真正的 attention 只对 Top-K 位置和 Loop 的局部窗口做 softmax。

### Gated Progressive Updates

官方说明每个 loop iteration 都有独立的 per-token gate，把候选更新按 token 难度写回 residual stream。第一遍更偏向建立全局上下文并保守写入，第二遍在已有上下文上完成修正和细化。这是 Loop Transformer 能够稳定接在已有 GLM-5 底座上的关键机制，配置文件中的 `loop_cycles` 只描述循环次数，gate 的具体张量属于模型实现。

### Hybrid KV Cache

两次 loop pass 使用不同的 KV bank。第一遍产生的稀疏 KV 由第二遍复用，第二遍在 Attention 可见性上只使用 `loop_swa_window = 128` 的局部滑窗 KV。两路 KV 可以在相同位置重叠，使第二遍的有效注意力范围接近一个局部窗口，而不是完整上下文的两倍。参考实现首先通过 mask 限制可见性，物理 cache 是否同步裁剪由具体 cache backend 决定。

按 `kv_lora_rank + qk_rope_head_dim = 512 + 64 = 576` 个 BF16 元素估算，单套 78 层的基础 KV 是 `576 × 78 × 2 bytes ≈ 87.75 KiB/token`。如果 backend 对第二遍做物理 128-token 裁剪，28 层的局部 KV 约为 3.94 MiB，未计 DSA indexer cache、分页元数据和框架额外状态。Hugging Face 参考实现的 `DynamicCompressedLayer` 会保留 cache bank，再由 `loop_window_mask` 屏蔽窗口外位置。

### 第二次 Loop 的 KV bank 复用

实现上，第二次 Loop 同时使用两路 KV。第一遍的 KV 不会被第二遍的新 KV 覆盖，第二遍会写入自己的 cache bank，然后在 attention 前把两路 bank 拼接起来。

```mermaid
flowchart LR
    X0["Loop 输入 x₀"] --> C0["Cycle 0\n28 层共享 block"]
    C0 --> KV0["KV₀ bank\ncache index 26–53"]
    C0 --> TOPK0["Top-K₀\n每层最多 2048 个位置"]
    C0 --> G0["gate β₀\nx₁ = x₀ + β₀(f₀(x₀) − x₀)"]

    G0 --> C1["Cycle 1\n再次执行同一组 28 层"]
    C1 --> KV1["KV₁ bank\ncache index 54–81"]
    TOPK0 -. "不重新运行 indexer" .-> SPARSE["KV₀ prefix bank\n只开放 Top-K₀"]
    KV0 --> SPARSE
    KV1 --> WINDOW["KV₁ current bank\n只开放 128-token sliding window"]
    SPARSE --> CAT["拼接两路 K/V\n一次联合 softmax"]
    WINDOW --> CAT
    CAT --> Y1["Cycle 1 attention output"]
```

每个 loop layer 的实际逻辑可以写成下面的伪代码：

```python
# 第一次访问共享 block
hidden, topk0, kv0 = layer(
    hidden,
    loop_cache_idx=layer_idx,          # 26..53
)

# 第二次访问同一组参数
hidden, _, kv1 = layer(
    hidden,
    prev_topk_indices=topk0,
    loop_cache_idx=layer_idx + 28,      # 54..81
    loop_prefix_key_values=kv0,
    loop_window_mask=sliding_window_128,
)
```

在第二次访问的 attention 内部，官方实现执行以下步骤。

1. 用第二遍更新后的 hidden 重新投影出 `KV₁`，并写入独立的 cache bank。
2. 直接接收第一遍保存的 `Top-K₀`，不再运行 indexer。
3. 用 `Top-K₀` mask 过滤 `KV₀` prefix bank，只保留第一遍选出的历史位置。
4. 用 128-token sliding-window mask 过滤 `KV₁` current bank，只保留第二遍的局部新 KV。
5. 将两路 K/V 在序列维拼接，对拼接后的 bank 做一次 softmax。两个 bank 在相同 token 位置发生重叠时，该位置会在联合 softmax 中出现两次。

这里的 `sliding_window_128` 是说明性写法，官方源码中的实际变量名是 `window_mask`。它的来源链是 `config.json` 的 `text_config.loop_swa_window = 128`，`GlmLoopTextConfig.attribute_map` 再把通用属性 `sliding_window` 映射到这个字段，`GlmLoopTextModel.forward` 调用 `create_sliding_window_causal_mask` 生成 `window_mask`，随后以 `loop_window_mask=window_mask` 传入每个 Loop layer。第一遍因为没有 `loop_prefix_key_values`，不会拼接这个 mask，第二遍才把它用于当前 KV bank。

窗口里的 K/V 数据来自第二遍自己的 hidden states。每个 Loop layer 对第二遍 hidden 重新执行 `kv_a_proj_with_mqa`，得到 512 维 latent KV 和 64 维 RoPE 分量，经过 `kv_a_layernorm`、RoPE 和 `expand_kv` 后写入第二遍 cache bank。mask 只决定哪些位置参与当前 query 的 attention，不负责生成 K/V。

因此，“最近 128 个 token”描述的是**位置范围**，而这个范围内的 K/V 数值来自**第二遍**。第一遍也会为同一批 token 产生自己的 `KV₀`，但它只通过 `Top-K₀` prefix bank 进入第二遍 Attention。某个最近 token 如果同时被 `Top-K₀` 选中，就会以 `KV₀` 和 `KV₁` 两份数值出现在拼接后的 attention bank 中。

对位置 `t` 的 query，第二遍 current bank 的可见窗口是：

```text
W(t) = { j | 0 ≤ j ≤ t 且 j > t − 128 }
     = [ max(0, t − 127), t ]
```

Prefill 时，整段序列的每个位置都会产生自己的第二遍 K/V，`window_mask` 让位置 `t` 只读取这 128 个位置。Decode 时，每生成一个新 token，它在第二遍重新产生一个新的 K/V，并追加到该层的第二遍 bank，当前 token 读取当前 token和前 127 个 token 的第二遍 K/V。更早的第二遍 K/V 即使存在于 bank 中，也会被 sliding mask 屏蔽。第一遍的远程历史则通过 `KV₀ + Top-K₀` prefix bank 提供。

所以“KV 复用”包含两层含义。第一遍的 **KV 数值**作为稀疏 prefix 被第二遍继续读取，第一遍的 **Top-K 选择结果**作为索引被第二遍直接复用。第二遍自己的 KV 仍然要重新计算，因为它的 hidden state 已经经过第一遍 Loop 更新。

整个 decoder 的有效 cache index 因此是 106 层。Prelude 使用 0–25，Loop 第一次使用 26–53，Loop 第二次使用 54–81，Coda 使用 82–105。这个 bank 划分来自官方 Transformers 实现中的 `loop_cache_idx`。

## MLA + DSA 注意力

配置中的 78 层全部标记为 `indexed_attention`。每层先用 DSA indexer 从历史 token 中选择最多 2048 个位置，再在 MLA latent 空间完成注意力计算。

| 组件 | 配置与含义 |
| --- | --- |
| Query 压缩 | `q_lora_rank = 2048` |
| KV 压缩 | `kv_lora_rank = 512` |
| RoPE 分量 | `qk_rope_head_dim = 64` |
| 非 RoPE 分量 | `qk_nope_head_dim = 192`，合计 `qk_head_dim = 256` |
| Value 头维度 | `v_head_dim = 256` |
| Query / KV heads | 64 / 64，MLA 仍以 latent KV 形式存储 |
| Indexer | 32 heads × 128，`index_topk = 2048` |
| 位置编码 | `rope_theta = 8e6`，`rope_interleave = true`，多模态 `mrope_section = [8, 12, 12]` |

### 两种索引复用

配置中的 `indexer_types` 有 21 个 `full` 和 57 个 `shared`。full indexer 位于物理层 0、1、2，以及 6、10、14、……、74，其余层复用选择结果。这延续 GLM-5.2 的层间 IndexShare 组织方式。

Loop 内还有第二层复用。官方说明第二次 loop pass 直接复用第一次 pass 生成的 attention indices，避免重新计算 indexer。前者是物理层之间的复用，后者是两次 loop pass 之间的复用，二者解决的是不同的开销。

## MoE 路由

```mermaid
flowchart LR
    x["hidden [B, S, 6144]"] --> router["sigmoid router\nnoaux_tc\nrouter dtype fp32"]
    router --> choose["Top-8 / 256 routed experts"]
    choose --> routed["8 个 routed expert\nSwiGLU\nintermediate 2048"]
    x --> shared["1 个 shared expert"]
    routed --> sum["加权求和\nrouted scaling 2.5"]
    shared --> sum
    sum --> out["hidden [B, S, 6144]"]
```

- `mlp_layer_types` 明确给出前 3 层 Dense、后 75 层 sparse MoE。Dense 层的 `intermediate_size` 是 12288，MoE expert 的 `moe_intermediate_size` 是 2048。
- 每个 sparse layer 有 256 个 routed expert 和 1 个 shared expert，每个 token 选择 8 个 routed expert。
- Router 使用 `scoring_func = sigmoid`、`topk_method = noaux_tc`、`n_group = 1`、`topk_group = 1`、`norm_topk_prob = true`，打分 dtype 固定为 fp32，路由输出整体乘 `routed_scaling_factor = 2.5`。
- loop 的两次访问会重新经过 MoE router，因此同一个 token 在两次 pass 中可以得到不同的 expert 选择。官方配置没有公布激活参数总数，页面不把它推算成官方数值。

## 原生多模态视觉塔

GLM-5.4 的顶层类是 conditional generation，并且配置包含独立的 `glm_loop_vision`。视觉塔是 24 层 ViT，hidden 1024、16 heads、`image_size = 448`、`patch_size = 14`、`temporal_patch_size = 2`、`spatial_merge_size = 2`，最后投影到文本流的 6144 维。顶层同时定义 image 和 video token，官方 API 将输入模态列为 video、image、text、file。

这使 GLM-5.4 与只接受文本的 GLM-5.3 本体区分开来。视觉 token 进入同一条 6144-wide 文本流，后续经过相同的 Prelude、Loop、Coda decoder。

## 权重与精度

官方主仓的 `quantization_config` 是 MXFP8。权重格式为 `e4m3`，scale 格式为 `ue8m0`，weight block 为 `[1, 32]`，activation scheme 为 dynamic。`modules_to_not_convert` 包含 embedding、LM head、RMSNorm、indexer norm 和 router gate 等敏感模块，因此主仓是带高精度保留模块的混合精度 checkpoint。官方同时提供 BF16 与 FP8 仓库，三种仓库共用本页架构。

## GLM 系列演进

| 模型 | 变化 |
| --- | --- |
| GLM-5.2 | MLA + DSA，引入每 4 层一次的 IndexShare 和 1M 上下文 |
| GLM-5.3 | 与 5.2 同 base 的后训练升级 |
| GLM-5.3-Flash | 34 层 KDA 线性注意力 + 11 层 DSA 的混合架构 |
| **GLM-5.4** | **Loop Transformer**，26 Prelude + 28 层共享 Loop 执行两次 + 24 Coda，加入 gated progressive updates、hybrid KV cache 和原生视觉塔 |

## 原始资料

- [Z.ai GLM-5.4 官方文档](https://docs.z.ai/guides/llm/glm-5.4)（Loop Transformer、gated updates、hybrid KV、索引复用、上下文与输入模态）
- [zai-org/GLM-5.4 模型卡](https://huggingface.co/zai-org/GLM-5.4)（模型类、参数规模、权重仓库与部署入口）
- [官方 `config.json`](https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json)（本地快照 `data/models/raw/glm-5.4.json`）
- [Transformers `modeling_glm_loop.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_loop/modeling_glm_loop.py)（loop gate、两次 pass 的 KV bank 与 Top-K 复用实现）
- [GLM-5 技术报告](https://arxiv.org/abs/2602.15763)（GLM-5 底座背景）
- [GLM-5.4 BF16 权重](https://huggingface.co/zai-org/GLM-5.4-BF16) / [GLM-5.4 FP8 权重](https://huggingface.co/zai-org/GLM-5.4-FP8)
