# DeepSeek V4.1 Flash 在 950DT 与 GB 系列上的预测

按 DeepSeek 2026 年 11 月 28 日发布的六档离线 Decode 点，TPOT 在 10 ms 以内时，950DT 的最高图示吞吐约为 **8,390 输出 token/s/卡**（64 请求/卡、7.63 ms），NVIDIA SM100 约为 **27,674**（256 请求/卡、9.25 ms）。GPU 原图以架构命名。评估器将同一条 SM100 曲线作为 GB200、GB300 的代理，两款产品各自的显存和解析硬件参数仍独立使用。[DeepSeek 发布说明和基准](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#performance-benchmarks)

## 在面板或命令行复算

在面板选择 DeepSeek V4.1 Flash、950DT 或 GB 系列，点击 **使用 DeepInfer 官方 Decode 条件**。报告中的「DeepInfer 官方参照」列出固定 EP64 配置的原图读数。「逐 batch 最优配置」会继续搜索并行切分，点的依据标明 950DT 官方读数或插值、SM100 读数或插值代理、解析估算。可在候选表中查看具体切分。[在线评估面板](https://yanlonghu.github.io/model-perf-eval/)

```sh
python3 -m perf_eval run examples/optimize-deepinfer-950dt.json
python3 -m perf_eval run examples/optimize-deepinfer-sm100.json
```

自定义卡型时，可按下面的命令复算 GB300 的架构代理。把 `--mega-kernel on` 改为 `off` 可对照未融合的解析曲线。下方两条官方参考曲线覆盖固定配方，开关对照包含后端、访存和通信建模差异，由此得到的差值属于情景估算。

```sh
python3 -m perf_eval predict --model deepseek-v4.1-flash --hardware GB300 \
  --stage decode --cards 64 --context 131072 --shared-prefix-tokens 126976 \
  --batches 8,16,32,64,128,256 \
  --quantization mxfp4 --mega-kernel on --speculation dspark \
  --draft-steps 3 --acceptance 0.75 --acceptance-mode per_position
```

## Decode 的测试条件与逐点结果

两个平台均在一个高速互联域内用 64 张卡部署一个模型副本，EP64、Attention DP64、TP1、CP1，每层 384 个路由专家及 64 个冗余专家副本。每请求上下文 131,072 token，基准先计算可共享前缀，再为各请求分别计算 4,096 个后缀 token。Decode 复用这些 KV。单卡 batch 在这个切分下等于每个 DP rank 的活跃请求数。[基准运行参数](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#sweeps-and-pareto-curves) · [共享前缀与稳态计时](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#stage-decoupling-and-metrics)

主模型使用 DeepInfer 的原始混合精度配方和域内 MegaMoE，草稿采用固定长度 DSpark，每轮提出 3 个候选。官方以假设的平均草稿接受比例 75% 将测得的每秒迭代数换为 token/s，每轮期望输出 `τ = 1 + 3 × 0.75 = 3.25`。本工具的 `per_position` 对应这一口径。默认的条件通过率 `conditional` 表示前一个候选通过后下一个候选也通过的概率，填入同样的 0.75 得到 `τ = 1 + 0.75 + 0.75² + 0.75³ ≈ 2.734`。[官方绘图公式](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/sweep/plot_pareto.py#L58-L75)

| 请求/卡 | 950DT 单用户 token/s | TPOT（ms） | 单卡输出 token/s | SM100 单用户 token/s | TPOT（ms） | 单卡输出 token/s |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 332.0 | 3.01 | 2,656 | 352.3 | 2.84 | 2,818 |
| 16 | 295.2 | 3.39 | 4,723 | 338.9 | 2.95 | 5,422 |
| 32 | 212.8 | 4.70 | 6,810 | 327.3 | 3.06 | 10,474 |
| 64 | 131.1 | 7.63 | 8,390 | 281.9 | 3.55 | 18,042 |
| 128 | 71.4 | 14.01 | 9,139 | 186.5 | 5.36 | 23,872 |
| 256 | 38.8 | 25.77 | 9,933 | 108.1 | 9.25 | 27,674 |

表中按原图的两个坐标轴读取点位，保留约 0.1 token/s 的单用户速度，TPOT 和单卡吞吐据此换算。TPOT 等于 1,000 除以单用户速度，单卡吞吐等于请求数/卡乘单用户速度。[950DT Decode 原图](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png) · [SM100 Decode 原图](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto.png)

评估器只对匹配上述模型、量化、融合、切分、上下文、共享前缀长度和接受口径的 Decode 副本校准时延。在 8 至 256 个请求/卡之间，各 rank 均分到整数请求时，对相邻原始点的**单轮迭代毫秒数**按请求数线性插值，再除以 3.25 得到 TPOT。例如 950DT 单卡 48 请求处于 32 与 64 请求中点，两端单轮约为 15.27 和 24.79 ms，对应估算 TPOT 约 6.16 ms。多副本吞吐按当前卡池的实际请求数和物理卡数换算。其余输入走算子解析模型，包括无共享前缀、其他投机策略、草稿长度、接受率、EP、TP 或超出原图的并发。默认共享前缀长度为零。输入共享前缀后，每个活跃 Attention DP rank 对这段可复用 KV 计一份，滑窗和草稿缓存继续按请求分配。预测时仍需检查当前负载的显存预算。官方端到端时间只校准整轮，逐算子的时间来自解析模型。[本项目曲线与插值实现](../perf_eval/deepinfer_reference.py)

## Prefill 的分块吞吐

SM100 使用 4 卡 EP4/DP4，950DT 使用 8 卡 EP8/DP8。两者均为单域、CP1、384 个路由专家和 32 个冗余专家副本，128K 上下文中仅最后 4,096 token 各自独立计算，共享前缀占 96.875%。解码器仅重放末尾 140 token。原图横轴为稳态测量窗口的平均每步毫秒数，纵轴仅统计未缓存输入 token。表中 token 预算是每个 DP rank 的分块容量。「冷输入 TTFT」曲线仍按完整请求和请求并发计算，供选择面向整段输入的配置。[原始运行命令](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#sweeps-and-pareto-curves)

| 每个 DP rank 的 token 预算 | 950DT 单步（ms） | 950DT 未缓存输入 token/s/卡 | SM100 单步（ms） | SM100 未缓存输入 token/s/卡 |
|---:|---:|---:|---:|---:|
| 2,048 | 79 | 25,800 | — | — |
| 4,096 | 149 | 27,500 | 59 | 69,100 |
| 8,192 | 275 | 29,800 | 104 | 79,400 |
| 16,384 | 524 | 31,200 | 191 | 86,100 |
| 32,768 | 1,031 | 31,800 | 372 | 88,000 |
| 65,536 | — | — | 744 | 88,000 |

两列数据分别从原图读取，单步时长取至毫秒，吞吐取至百 token/s。原图使用实际完成的未缓存 token 数计算吞吐，部分 step 可能未用满 token 预算。[950DT Prefill 原图](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/prefill_pareto_ascend.png) · [SM100 Prefill 原图](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/prefill_pareto.png)

## 量化、后端和 MegaMoE 的适用范围

| 权重与硬件 | 可用选项 | 建模方式 |
|---|---|---|
| DeepSeek 原始 1017 检查点，950DT、GB200、GB300 | `quantization=auto/mxfp4`，`mega_kernel=auto/on/off` | 路由专家 MXFP4 权重、FP8 激活（W4A8）。域内融合可用，单 rank 或跨域候选在自动模式下采用分立算子。显式开启只搜索能使用融合的切分。 |
| NVIDIA 转换的 NVFP4 检查点，GB300 | `quantization=nvfp4`，`mega_kernel=auto/off`，`speculation=none` | 对应 vLLM 的四卡 TP4、EP1 自回归部署。评估器按每副本四卡搜索，输出解析估算，Engram 查表权重计入主机内存。 |
| 其余精度情景 | 按硬件选择 INT8/INT4、FP8、MXFP8 或 MXFP4 W4A4 | 重算主模型路由专家的权重、计算、访存和通信。[按卡型选择量化](quantization.md) |

**原始 MXFP4。** 路由专家的每 32 个 4-bit 权重共用一个 8-bit scale，权重每参数约 `0.5 + 1/32` 字节。激活按 FP8，专家矩阵乘使用 W4A8 对应的算力。共享专家及其他模块分别保留自身精度。950DT 的公开稠密微基准在 M=4096、N=7168、K=16384 时，FP8×FP4 与 FP8×FP8 均为 861 TFLOP/s，FP4×FP4 为 1,701 TFLOP/s。矩阵形状和激活精度都会改变可用算力。[DeepInfer 低精度说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#low-precision-computation) · [路由专家计算类型](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L179-L195) · [950DT 算子基准](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md)

**MegaMoE。** 域内融合路径将专家分发、分组矩阵乘、激活及专家结果汇聚放入一个可重叠执行的内核。解析模型以专家计算与访存时间、`Dispatch + Combine` 的较大者估计流水化关键路径。通信保留各自的拓扑下限，计算仍受共享和路由专家争用矩阵单元影响。关闭时分开估计中间激活读写及各阶段时间，允许 Dispatch 与共享专家计算重叠。该开关控制 MoE 融合。Attention、Indexer、mHC 等模块继续独立计时。[DeepInfer 内核说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#kernel-implementation) · [GPU MegaMoE](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#mega-moe-inference)

**NVIDIA NVFP4。** 模型卡将 40 层中 384 个普通路由专家的三组投影改为每 16 个值一组的 NVFP4 权重与 NVFP4 激活（W4A4），Engram 表转为 MXFP4 并放在 CPU，Attention、共享专家等保留源精度。模型卡给出四张 GB300 的 vLLM TP4 自回归启动条件和质量验证，该 vLLM 配方将每副本并发上限设为 128。工具按该切分估算专家算力、访存与 TP 通信。CPU 随机查表及主机传输引入的额外延迟仍待测量，吞吐估值可能偏高。该文档另列 SGLang TP4 的 DSpark 功能和准确率验证，该运行路径缺少逐负载性能曲线。本工具的 NVFP4 预测采用 vLLM 配方。[NVIDIA 固定版本模型卡](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/blob/3ae9c0d3fbbea5370bd06e679d22044db15883f1/README.md) · [vLLM Engram 支持](https://github.com/vllm-project/vllm/pull/61530)

NVIDIA 的 Transformer Engine 支持矩阵将数据中心 Blackwell（计算能力 10.0、10.3）列为支持 NVFP4，将 Hopper（9.0）列为未支持。因此 H20、H200 沿用各自模型配方。GB200 具有 Blackwell 的格式能力。当前可核对的 NVIDIA 模型卡把这项 vLLM 部署验证在四张 GB300 上，所以工具只给 GB300 提供该部署配方。[NVIDIA 数据类型与硬件支持矩阵](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) · [NVIDIA 模型卡与部署命令](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/blob/3ae9c0d3fbbea5370bd06e679d22044db15883f1/README.md#deploy-with-vllm)
