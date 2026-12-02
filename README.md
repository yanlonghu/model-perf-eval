# 大模型推理性能评估

给定模型、硬件、卡数与上下文长度，搜索满足显存预算的并行切分，预测不同单卡并发下的延迟、吞吐和卡租成本。可直接使用[在线评估面板](https://yanlonghu.github.io/model-perf-eval/)。

## 多组硬件对比

在[硬件对比面板](https://yanlonghu.github.io/model-perf-eval/?view=hardware)添加 2–32 个方案。每组可独立设定卡型、物理卡数、路由专家量化、MoE 融合内核和八卡月租，也可比较同一卡型的不同部署。模型、推理阶段、上下文、投机、单卡并发档位、时延目标和利用率由所有方案共用。

Decode 按单用户输出速度叠加各方案的单卡吞吐曲线和每百万输出 token 的成本曲线。Prefill 以 TTFT 为横轴，按冷输入 token 计量。汇总表在共同的延迟目标内选每组吞吐最高的扫描点，标出单卡吞吐最高、已报价方案中成本最低的方案，并给出每元租金可产出的 token 数。未达标的方案保留状态，未填月租的方案可照常比较性能。展开逐点明细可查看每个 batch 的切分与预测依据。浏览器支持导出 HTML、JSON，命令行 `compare` 还会导出 CSV。

## 读懂一条曲线

**Decode** 图的横轴是单用户每秒得到的输出 token，纵轴是每张物理卡的输出 token/s，点标签是单卡 batch。例如 64 张卡时，`bs-2` 表示全池同时服务 128 个请求。如果 TPOT 为 10 ms，则单用户得到 100 token/s，单卡产出 200 token/s。每个点都可查看 EP、Attention TP/DP 和副本数。

**Prefill** 图比较不同单卡 batch 下的首 token 计算延迟和单卡输入吞吐，按完整冷输入估算。给出八卡月租与可售利用率后，还可以查看每百万输入或输出 token 的租金成本。月租按 30 天折算，分母包含预算内全部物理卡。

**DeepInfer 官方参照**支持 DeepSeek V4.1 Flash 的 950DT、GB200 和 GB300。选择卡型后，点击「使用 DeepInfer 官方 Decode 条件」可对照 64 卡、128K 上下文、共享前缀 126,976 token、固定 DSpark 三步的结果。TPOT 在 10 ms 内的官方扫描点中，950DT 最高约 8,390 输出 token/s/卡，SM100 约 27,674。GB200 和 GB300 共享 SM100 架构代理。还可调整路由专家量化与 MegaMoE 融合，对比其他配置的解析预测。[测试条件、逐点数据与命令](docs/deepinfer.md)

所有模型均可按卡型选择主模型路由专家的权重与激活精度，例如 910B 的 INT4 W4A8、H200 的 FP8、950DT 的 MXFP8。[量化选项与计算口径](docs/quantization.md)

## 模型与硬件

| 模型 | 文本推理建模范围 |
|---|---|
| DeepSeek V4.1 Flash | 40 层主干、滑窗与稀疏注意力、Indexer、Engram、MoE、投机草稿 |
| GLM-5.4 | 基于公开 GLM-5.3 结构的研究代理，重复层和草稿开销属于仿真假设 |
| LongCat-2.0 | 双注意力块、实体和零专家、原生 MTP |
| Kimi K3 | KDA 与全历史 MLA，以及配套社区草稿 |
| Kimi K3.1 Pro | KDA 与 Top-2048 稀疏注意力，以及配套社区草稿 |

卡型包括昇腾 910B、910C、950DT 和 NVIDIA H20、H200、GB200、GB300。报告标出各运行点采用的依据。解析估算受硬件系数、缓存格式和实际负载的投机接受率影响。[预测方法](docs/prediction.md) · [并行切分与成本公式](docs/optimizer.md) · [LongCat](docs/models-longcat.md) · [Kimi](docs/models-kimi.md)

大 EP 的通信下限按单个模型副本估算。GB200、GB300 和 950DT 超节点在 EP64 时，每层 Dispatch、Combine 各至少 25 μs，在 EP128 时各至少 50 μs。910B、H20、H200 的对应值为 100 μs 和 200 μs。实际估算还计入启动与数据传输耗时，再与下限取较大值。[专家通信公式与部署假设](docs/optimizer.md#大-ep-下的专家通信)

## 本地运行

本地版本使用 Python 3.9 或更高版本和标准库。克隆后运行以下命令，或在 macOS 双击“启动评估.command”。

```sh
git clone https://github.com/yanlonghu/model-perf-eval.git
cd model-perf-eval
python3 -m perf_eval serve --open
```

同一次评估也可以从命令行运行并导出 HTML、CSV 和 JSON。下面的例子比较 32 张 910B、128K 上下文、四档单卡并发下的 Decode 性能。成本通过可选的 `--rent-8-cards` 和 `--utilization` 参数计算。

```sh
python3 -m perf_eval predict --model deepseek-v4.1-flash --hardware 910B \
  --stage decode --cards 32 --context 131072 --batches 0.125,1,4,8 \
  --speculation dspark --draft-steps 3 --acceptance 0.75 --target-ms 10

python3 -m unittest discover -s tests -q
```

## 网页部署

GitHub Pages 从 `main` 分支的 `docs/` 目录提供站点。网页首次打开会从本站加载固定版本的 Pyodide 运行时，在浏览器的 Web Worker 中执行同一套 Python 计算。修改评估代码、场景或界面后运行 `python3 scripts/build_pages.py`，将更新后的静态文件一同提交。离线环境可使用本地 Python 版本。
