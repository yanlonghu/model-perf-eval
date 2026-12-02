# 按硬件选择路由专家量化

预测面板中的「主模型路由专家量化」适用于五个模型的 Decode 和 Prefill。W 表示权重位宽，A 表示矩阵乘输入激活位宽。自动模式沿用模型原有配方。显式选项按下表限制，可在网页选择或传给 CLI 的 `--quantization`。

| 物理卡 | 量化选项（CLI 值） | 依据 |
|---|---|---|
| 昇腾 910B、910C | INT8 W8A8（`int8_w8a8`）、INT4 × INT8 W4A8（`int4_w4a8`）、INT4 W4A4（`int4_w4a4`） | vLLM Ascend 列有 A2/A3 的 V4.1 Flash W8A8、W4A8 部署。W4A4 用于算子情景推演。[部署指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html) · [量化算法](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/quantization.html) |
| Hopper H20、H200 | FP8 W8A8（`fp8`） | Hopper 支持 FP8。MXFP8 的数据中心支持始于 Blackwell。[NVIDIA 硬件矩阵](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) |
| Blackwell GB200、GB300 | MXFP4 权重 × FP8 激活（`mxfp4`）、MXFP4 W4A4（`mxfp4_w4a4`）、MXFP8 W8A8（`mxfp8`）、FP8 W8A8（`fp8`） | 按激活与权重分别选择数据宽度和计算上限。[Blackwell MMA 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma) · [DeepInfer 专家实现](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py) |
| 昇腾 950DT | `mxfp4`、`mxfp4_w4a4`、`mxfp8` | CANN 的 MX 矩阵乘覆盖 FP4、FP8，DeepGEMM-Ascend 给出了相应的稠密实践结果。[CANN 算子](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TMATMUL_MX.md) · [950DT 微基准](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md) |

DeepSeek V4.1 Flash 在 GB300 另有 `nvfp4` 选项，采用 NVIDIA 的四卡 TP4、CPU Engram 检查点配方。其分块和布局与 MXFP4 分别计量。[NVIDIA 模型卡](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4)

## 精度怎样进入预测

一般量化情景只替换主模型路由专家的 gate、up、down 三块矩阵。共享专家、Attention、KV 和独立草稿使用基础配方。主模型单个专家有两块 [I,D] 和一块 [D,I] 权重，D 为专家输入宽度，I 为中间宽度。显存按驻留专家数计算，单步 HBM 读量按本步触及的专家数计算。权重与激活采用以下仿真假设。

| 情景 | 权重与缩放因子 | 激活与缩放因子 |
|---|---|---|
| INT | 位宽 × 参数量 ÷ 8，每个输出通道另计一个 FP32 scale | 每行激活按位宽打包，另计一个 FP32 scale |
| FP8 | 每个数 1 字节，按 128 × 128 tile 计一个 FP32 scale | 每行每 128 个数计一个 FP32 scale |
| MX | 权重每 32 个数计一个 1 字节 scale | 每行每 32 个数计一个 1 字节 scale |

负载模型按量化的专家输入估计 Dispatch，Combine 按原模型输出精度；分立专家内核计入中间激活的读写。W4A8 的矩阵乘使用设备的 8 位计算上限。910B/C 的 INT4 W4A4 同样保守使用 INT8 上限，压缩收益体现在数据量；运行时重排、FlatQuant 平滑与额外转换的耗时须按实际后端校准。MXFP4 W4A4 的稠密 FP4 上限采用 GB200 10、GB300 15 PFLOP/s/卡，950DT 按当前 8 位算力的两倍估算。算子利用率、通信、其他层和显存约束继续参与预测。[GB200 规格](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) · [GB300 规格](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) · [950DT 同形状 GEMM 数据](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md)

DeepInfer 官方 Decode 图的专家精度为 MXFP4 权重 × FP8 激活。仅当模型、卡型或架构代理、精度、融合、并行和工作负载都匹配时，工具使用原图读数或图内插值。切换精度后，曲线、显存可行性与单位成本均采用解析结果。其他模型选择一种硬件格式，表示对转换后专家做容量与性能估算，实际检查点、内核适配和精度需要分别验证。[DeepInfer 对照条件](deepinfer.md)
