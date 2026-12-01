# 从模型结构到时延、吞吐与显存

评估器将单卡 batch 换算为全池请求数，再分配给独立模型副本。每个运行点取最忙副本的处理时间和最忙 rank 的显存用量。不同 batch 可以选择不同的专家并行、张量并行及副本数。[并行搜索与曲线解释](optimizer.md)

## 各模型的计算路径

| 预测配置 | 主要工作量和假设 |
|---|---|
| DeepSeek V4.1 Flash | 主干与草稿分别累计 Attention 投影、索引选择、稀疏 Attention、Engram、MoE 和词表头。冷 Prefill 模拟前 20 层处理整段输入、后 20 层重放至多 128 个末尾位置的路径 |
| GLM-5.4 | 使用 GLM-5.3 公开检查点作为形状代理，显式指定重复执行的中间层。重复层共享权重，增加注意力和前馈执行时间 |
| LongCat-2.0 | 按双 Attention、实体与恒等映射专家、共享索引和原生 MTP 计算 |
| Kimi K3 与 Kimi K3.1 Pro | 对 69 个 KDA 层计递归状态，对其余 24 层分别建模全序列 MLA 与带索引的稀疏注意力。选择配套草稿后另计草稿权重、KV 和工作区 |

模型结构、草稿来源及量化假设分别列在对应说明中。[DeepSeek 算子公式](theory.md) · [GLM 代理模型](glm.md) · [LongCat 检查点](models-longcat.md) · [Kimi 两种注意力结构](models-kimi.md) · [Kimi 草稿检查点](kimi-draft.md)

## 投机解码

默认接受口径为 `conditional`。设 K 为每轮提出的候选 token 数，p 为此前候选均通过时、下一个候选通过的条件概率。输入一个统一的 p 时，期望每轮有效输出为 **1 + p + p² + … + pᴷ**。其中 1 是主模型的保底输出。DSpark Decode 也可选择 `per_position`，以每轮平均接受的草稿占全部 K 个候选的比例 a 计量，期望输出为 **1 + K × a**。主模型验证 K+1 个位置，TPOT 为主模型验证与草稿生成耗时之和除以该期望值。真实接受率随提示分布、采样策略和候选位置而变化。

- **MTP** 按顺序生成候选。LongCat 使用原生 MTP，DeepSeek 与 GLM 提供单层递归执行的结构代理，可用于分析投机深度的影响。
- **DSpark** 对一个候选块计算草稿，再计顺序 Markov 校正。DeepSeek 采用配套检查点结构，GLM 采用假设草稿形状，两款 Kimi 各有配套社区权重。
- **DFlash** 使用来自目标层的特征和块草稿。Kimi K3 采用配套权重。DeepSeek 和 GLM 使用五层稠密草稿的假设结构来估计潜在开销。

方法来源与模型参数可分别核对。[DeepSeek 公开推理实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py) · [DeepSeek-V3 MTP 论文](https://arxiv.org/abs/2412.19437) · [DFlash 作者项目](https://z-lab.ai/projects/dflash/)

## 如何使用设备系数

计算时间取决于模块实际使用的精度、矩阵形状和有效算力，传输时间取决于 HBM 或互联的有效带宽。小 batch 还可能由算子启动主导。代码为每种设备配置默认效率、启动时延和拓扑。跨精度解包、量化重排、通信重叠和特定后端的内核效率都是实际部署需要校准的参数。

对 950DT、GB200 和 GB300 的 DeepSeek V4.1 Flash，预测支持 MXFP4 权重搭配 FP8 激活，以及域内 MegaMoE 融合。匹配 DeepInfer 离线条件的 Decode 副本可采用官方图读数或单轮时延插值。GB300 另提供 NVIDIA NVFP4 检查点的 vLLM TP4 自回归解析配方。Prefill 原图按未缓存 token 和分块时间单独展示。[模型精度、执行后端与两阶段测试条件](deepinfer.md)

容量与带宽使用十进制单位。设备具有多个 rank 时逐 rank 检查显存，单卡吞吐仍以物理卡张数计。冷 Prefill 对应模型处理输入直至首 token 的时间。端到端在线延迟另受排队、网络和调度影响。
