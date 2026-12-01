# Kimi 的投机 Decode 估算

预测器使用下列已发布的 BF16 草稿权重。三种草稿均读取目标网络的中间层，复用目标词表头。各训练集的接受率不同，曲线使用面板填写的逐位置条件接受概率。

| 目标和草稿 | 草稿网络 | 草稿注意力跨度 | 每轮最多候选 |
|---|---|---:|---:|
| Kimi K3 · [RadixArk DSpark](https://huggingface.co/RadixArk/Kimi-K3-DSpark/tree/3c5bac301d9cf392706189d82ed947feca6c2f0f) | 5 层，22.49 亿参数，64 个 Q 头、16 个 KV 头，头维 64，Markov 秩 256 | 全上下文，发布方训练长度 65,536 | 7 |
| Kimi K3 · [Modal DFlash](https://huggingface.co/modal-labs/Kimi-K3-DFlash/tree/c192d15a43407bf758b5ae0880d5c72052fef1de) | 6 层，25.98 亿参数，32 个 Q 头、8 个 KV 头，头维 128 | 滑窗 4,096 | 15，另含一个已知起始 token |
| Kimi K3.1 Pro · [Inferact DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark/tree/50f5a10c9385fb9a225c534dda8f7a1f5ae87110) | 5 层，24.80 亿参数，96 个 Q 头、16 个 KV 头，头维 64，Markov 秩 512 | 滑窗 2,048 | 7 |

草稿模型的隐藏维都是 7,168，FFN 宽度都是 14,336。按相同 Attention TP 切分各层 Q/K/V/O 和 SwiGLU 矩阵，特征融合矩阵和 Markov 权重在组内复制。模型文件不含独立的词表头，其权重显存已计入目标模型，每轮草稿另计一次读取及输出计算。

单轮耗时包括新接受位置的目标特征融合、每个草稿层的块注意力与 FFN、TP 通信、词表头，以及 DSpark 的顺序 Markov 计算。KV 按 BF16 缓存。短于发布块长的设置按实际参与的候选位置计算；固定宽度填充、调度或额外跨卡采样会改变部署耗时。K3 DSpark 在超过训练长度的场景属于外推，接受率需用业务数据校准。发布方基准使用各自的 GPU、后端与数据集，工具导出的曲线均为理论预测。
