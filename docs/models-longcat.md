# LongCat-2.0 的性能模型

模型表中的 LongCat-2.0 对应美团发布的 1.6T 文本模型，平均每个 token 激活约 48B 参数。评估覆盖冷 Prefill、普通 Decode 和原生 1 至 3 步 MTP。官方模型卡介绍了 1M 上下文训练，当前选择器按发布的配置文件校验 262,144 个位置，上下文和草稿续写一起占用位置额度。[模型卡](https://huggingface.co/meituan-longcat/LongCat-2.0/blob/834bf5ffe3047aa9f6cc7a64a9bc068b146b8274/README.md) · [配置文件](https://huggingface.co/meituan-longcat/LongCat-2.0/blob/834bf5ffe3047aa9f6cc7a64a9bc068b146b8274/config.json)

## 一次前向计算了什么

| 模块 | 计算与存储口径 |
|---|---|
| Shortcut MoE | 38 个块，每块有两个 MLA 和两个宽度 12,288 的门控 FFN，另有一条路由专家分支。隐藏宽度 8,192。路由器对 768 个实体专家和 128 个恒等映射打分，在 896 个候选中选 12 个。实体专家宽度 2,048，恒等映射仅参与门控。预测假设平均 8 个实体专家参与计算。|
| 稀疏 MLA | 64 个头。Q 低秩宽度 1,536，KV 低秩宽度 512。每头的位置编码宽度 64、非位置编码宽度 128、值宽度 128。采用吸收投影的 MLA，注意力核心的 FLOPs 为 2 × 查询位置数 × 本 rank 头数 × 选中的历史位置数 × (2 × 512 + 64)。每个查询最多选 2,048 个位置，其中保留起始 16 个和最近 1,024 个。|
| 跨层索引 | 32 个索引头，每头 128 维。两次主干 MLA 共享一次索引，一共 38 次。每个查询依照可见前缀估算索引扫描及分数读写。SGLang 公开实现先保留起始和最近位置，然后在统一的 Top-2048 预算中选择。|
| N-gram | 每个 token 对 16 张表各查 1 行，每行 512 维，通过 16 个 512 × 8,192 的投影与普通词嵌入合并。约 135B 个表参数计入权重容量。访存按查到的行和投影矩阵计算。|
| MTP | 量化 checkpoint 的权重索引只有一组物理 MTP 层，包括独立词嵌入、16,384 × 8,192 融合投影、一层 MLA 和一个稠密 FFN。递归生成 k 个候选，主干一次验证 k+1 个位置。三次草稿共享一次索引及已有 LM head，草稿关闭 N-gram。若逐步条件接受概率为 p，预计提交 1+p+…+pᵏ 个 token。|

来源包括[美团技术发布](https://tech.meituan.com/2026/07/12/LongCat-2.0-Open-source.html)、[模型配置](https://huggingface.co/meituan-longcat/LongCat-2.0/blob/834bf5ffe3047aa9f6cc7a64a9bc068b146b8274/config.json)和 [SGLang GPU 实现](https://github.com/sgl-project/sglang/pull/30042/files)。

## 权重和 KV 如何分摊

设备档位为 INT8 的 910B、910C 采用官方 INT8 checkpoint，MLA 的线性层保留 BF16。其余设备采用官方 FP8 checkpoint，矩阵按设备的 8-bit 峰值估算。表中列出每类张量的总字节，含相应量化尺度。每组张量按名字和张量头中的数据类型与形状归集，总字节与两个发布索引的 metadata.total_size 分别一致。[INT8 权重索引](https://huggingface.co/meituan-longcat/LongCat-2.0-INT8/blob/b2c604b34b3580ee542272bd9dccaa316749be93/model.safetensors.index.json) · [FP8 权重索引](https://huggingface.co/meituan-longcat/LongCat-2.0-FP8/blob/d5f32b1aaee4682826d927ec25433da84b281fd0/model.safetensors.index.json)

| 张量类别 | INT8，字节 | FP8，字节 | 每 rank 的放置方式 |
|---|---:|---:|---|
| 主干实体专家 | 1,469,596,041,216 | 1,469,237,428,224 | 除以 EP |
| 主干词表、N-gram 查表权重、分头投影、稠密 FFN | 312,627,183,616 | 305,457,297,408 | 除以 TP |
| 主干门控、低秩输入投影、索引、N-gram 投影、归一化等 | 4,480,383,488 | 3,125,963,776 | 每 rank 各一份 |
| MTP 的 TP 权重 | 3,309,387,776 | 3,215,063,552 | 开启 MTP 时除以 TP |
| MTP 的复制权重 | 50,417,920 | 24,996,352 | 开启 MTP 时每 rank 一份 |
| 发布包中 MTP 的 N-gram 表及投影 | 270,091,960,320 | 270,091,960,320 | 按配置关闭，假设加载器跳过这些张量 |
| 发布包总计 | 2,060,155,374,336 | 2,051,152,709,632 | |

每个请求的主干 KV 包括 76 份 BF16 的 576 维压缩向量和 38 份索引键。FP8 档按每个索引键 128 字节加 4 字节尺度，INT8 档按 256 字节 BF16 键估算。一个 TP 组的各 rank 保留服务请求所需的完整压缩 KV。开启 MTP 时增加一层草稿 KV、一份索引键和候选位置。16 张 N-gram 表采用 TP 内词表切分，投影常驻每个 rank。[N-gram 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/n_gram_embedding.py) · [SGLang 部署配方](https://docs.sglang.io/cookbook/autoregressive/Meituan/LongCat-2.0)

## 曲线的适用范围

- **专家激活数和路由分布。** 8 个实体专家是按约 48B 的平均激活规模选取的估算值。热点 rank 的路由次数与触达专家数采用工具共用的均匀路由负载上界。真实门控随输入变化。
- **上下文和批处理。** 冷 Prefill 每请求按最多 1,024 个 token 分块，按因果关系累加可见前缀并按 2,048 封顶稀疏注意力，最后仅在每条序列末尾计算一次 LM head。Decode 在批内最繁忙的 attention 组计时，目标和草稿耗时之和按平均提交 token 数摊销。
- **内核与并行。** 当前统一搜索选择 EP、TP、attention DP 和副本数，使用设备档位的实效带宽、算力系数和启动延迟。层级索引的具体粗筛比例、核间重叠程度和专用 KVP 组依运行时而定。当前采用全前缀索引扫描，分别累计两条 ScMoE 分支所需的资源时间，KV 驻留在设备显存。美团的 Atlas A2 示例使用 64 卡 Prefill 和 128 卡 Decode，并实现了索引与 MLA 并行、Dense 与 MoE 分支并行和 KVP。此处生成的曲线是工程估算，可用同配置的运行日志校准。[昇腾实践样例](https://github.com/meituan-longcat/SGLang-FluentLLM/blob/npu/npu_test/ReadMe.md) · [美团优化说明](https://tech.meituan.com/2026/07/12/LongCat-2.0-Open-source.html)
