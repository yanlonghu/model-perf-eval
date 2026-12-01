# Kimi K3 与 Kimi K3.1 Pro 的评估口径

本工具预测两个 Moonshot AI 检查点的文本 Prefill 与 Decode。两者均为约 2.8T 总参数、约 104B 激活参数，最大上下文为 1,048,576 token。视觉塔与多模态投影合计 894,717,952 字节，纯文本部署时从每个检查点扣除。来源为 [Kimi K3 官方配置](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) 和 [Kimi K3.1 Pro 官方配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json)。

| 文本结构 | Kimi K3 | Kimi K3.1 Pro |
|---|---|---|
| 主干 | 93 层，隐藏维 7,168 | 相同 |
| KDA 线性注意力 | 69 层，96 个 128 维头，短卷积宽 4 | 相同 |
| 其余 24 层 | Gated MLA，读取整个历史 | Gated DSA，每层用 32 个 128 维索引头扫描历史并选最多 2,048 个 token |
| MLA | Q 低秩 1,536，KV 低秩 512，另存 64 维键分量 | 相同 |
| 前馈与路由 | 首层稠密前馈宽 33,792，余下 92 层每层 896 选 16，另有 2 个共享专家 | 相同 |
| 潜空间 MoE | 路由在 7,168 维执行，分派与专家输入为 3,584 维，专家中间维 3,072；共享专家在 7,168 维执行 | 相同 |
| 投机解码配方 | 社区 DSpark、DFlash | 社区 DSpark |

两个目标检查点的原生 NextN 层数都是 0。各社区草稿的配方与来源见[投机草稿说明](kimi-draft.md)。投机验证的目标主干执行「草稿步数 + 1」个位置，缓存与预算包含草稿；Prefill 每个请求计算最后一个位置的词表头。详细配置可对照 [K3 参考推理代码](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/modeling_kimi_linear.py) 与 [vLLM 对两个模型的说明](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-11-04-kimi-k31-pro.md)。

## 权重与缓存

从完整索引读取每个文本权重名，按其张量类型匹配对应 shard 文件头的物理字节数。93 层中重复的张量使用相同形状与 dtype。MoE 专家的三块矩阵各按 MXFP4（每 32 个值 16 字节数据、1 字节比例因子）计；张量分组总和与两个检查点的总大小分别核对。此处 GB = 10⁹ 字节。[K3 权重索引](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/model.safetensors.index.json) · [K3.1 Pro 权重索引](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/model.safetensors.index.json)。

| 每个 rank 权重公式中的项（GB） | K3 | K3.1 Pro |
|---|---:|---:|
| 路由专家，除以 EP | 1,446.456066048 | 1,446.456066048 |
| 注意力头、共享及稠密 FFN、词嵌入与词表头等，除以 TP | 102.011355136 | 102.011355136 |
| 每个 rank 复制的权重 | 11.498185728 | 11.855238144 |
| 文本权重合计 | 1,559.965606912 | 1,560.322659328 |

布局采用专家并行、头并行和词表并行。归一化、路由、潜空间进出投影、索引器和 MLA 的低秩输入投影在每个 rank 上复制。每个 rank 的权重等于表中三项按对应缩放系数相加。假设路由专家以压缩形式常驻。GB200/GB300 的专家乘法采用卡型配置的量化峰值，其他设备按在线解包、BF16 计算峰值估算。在线解包的额外代价、硬件对该格式的适配程度需要部署实测。若部署转换为 INT8/BF16 常驻，还需按转换后格式重算显存与访存。

一个 TP 组内，单请求、每层保留一份量化的 576 字节 MLA 缓存条目。Pro 每层另保留 1 个 132 字节索引键。两者分别占用 13,824 和 16,992 字节/历史 token/rank。KDA 的 69 层按头切分，各层为每条请求保留「本地头数 × 128 × 128」的 FP32 递归状态，以及 Q/K/V 的 BF16 短卷积历史。默认卷积保留 3 行，投机额外保留候选行，并按各层保存验证状态估计回滚空间。峰值显存还包含层间残差、激活、分块索引或本地词表工作区，以及所选草稿的权重和缓存。这里假设文本 KV 采用 FP8 或等宽格式，适配后端可改变实际字节数。[vLLM 缓存布局](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-11-04-kimi-k31-pro.md) · [vLLM KDA 状态形状与精度](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/mamba_utils.py)。

## 延迟与寻优

- 单个 MoE 路由专家的三块矩阵各含 3,584 × 3,072 个元素；计算量为「实际收到的位置数 × 3 块矩阵 × 3,584 × 3,072 × 2 FLOPs」。访存按最忙 rank 触及的常驻专家数估计。EP 分派与合并传输 3,584 维 BF16 激活，共享专家可与分派重叠。
- Decode 的 KDA 状态访问与历史长度无关。K3 每个位置按全历史的压缩 KV 读取量计。Pro 分开计算索引投影、全历史打分、扫描分数选 TopK、稀疏 MLA 四项。实现按一次写入和一次读取全历史分数近似选择代价，具体 top-k 内核需实测校准。K3 在长序列上的访存会超过 Pro，短序列时 Pro 有额外索引开销。
- 冷 Prefill 按 1,024 token 分块。首个 query 可见 1 个键，最后一个可见完整前缀。K3 的全长算力按可见键求和，Pro 的稀疏算力对每个 query 截至 2,048 键，索引打分仍覆盖全部前缀。等长块按平均可见前缀计算 roofline，用 64 query 的复用粒度估计 HBM 扫描次数。首次冷启动的权重加载、排队、前缀命中和图像编码均在这个口径以外。
- 两个模型都要求 EP 均分 896 个专家，每个 DP×TP 副本内 TP 不超过本机通信域。索引器复制，MLA/KDA 的 96 个头按 TP 均分。给出曲线的每个点都是在显存预算内的估算值，逐 batch 寻优的结果可以选择不同布局。
