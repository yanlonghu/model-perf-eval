"""Command line entry points for reproducible evaluations."""

import argparse
import math
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .catalog import DEVICES, MODELS, STAGES, STRATEGIES, defaults
from .core import (
    EXAMPLES,
    compare,
    evaluate,
    load_json,
    scenario_file,
    scenario_title,
    sweep,
)
from .execution_options import ACCEPTANCE_MODES, MEGA_KERNELS, QUANTIZATIONS, recipes_for
from .model_registry import PROFILES
from .report import LABELS, VALUES, display, dump_report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m perf_eval", description="模型性能评估工具")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("examples", help="列出内置场景")
    pred = sub.add_parser("predict", help="根据部署条件搜索并行切分，按 batch 输出两条预测曲线")
    pred.add_argument("--model", choices=MODELS)
    pred.add_argument("--hardware", "--device", choices=DEVICES)
    pred.add_argument("--stage", choices=STAGES)
    pred.add_argument("--cards", type=int, help="可用物理卡总数")
    pred.add_argument(
        "--context", dest="context_tokens", type=int, help="每个请求的上下文长度，单位 token"
    )
    pred.add_argument("--shared-prefix-tokens", type=int, help="请求间复用的上下文前缀 token 数（默认 0）")
    pred.add_argument("--speculation", choices=STRATEGIES)
    pred.add_argument("--quantization", choices=QUANTIZATIONS, help="路由专家量化格式，按模型与卡型校验")
    pred.add_argument("--mega-kernel", choices=MEGA_KERNELS, help="单个高速互联域内启用 MegaMoE")
    pred.add_argument("--acceptance", type=float, help="按指定口径填写的草稿接受比例，0–1")
    pred.add_argument("--acceptance-mode", choices=ACCEPTANCE_MODES,
                      help="conditional 为条件通过率，DSpark 的 per_position 为平均草稿接受比例")
    pred.add_argument("--draft-steps", type=int, help="每轮提出的草稿 token 数")
    pred.add_argument(
        "--batches",
        "--batches-per-card",
        help="单卡 batch（请求/物理卡），多个值用逗号分隔，例如 0.125,1,16",
    )
    pred.add_argument(
        "--target-ms", dest="latency_target_ms", type=float, help="可选 TPOT 或首 token 延迟目标"
    )
    pred.add_argument(
        "--rent-8-cards", dest="monthly_rent_8_cards", type=float, help="8张物理卡的30天租金（元）"
    )
    pred.add_argument("--utilization", type=float, help="全天可售利用率（0至1，默认0.5）")
    pred.add_argument("--out", type=Path, help="新建报告目录")
    for name, desc in (("run", "评估一个场景"), ("sweep", "扫描一个或多个参数")):
        task = sub.add_parser(name, help=desc)
        task.add_argument("scenario", help="场景名或 JSON 路径")
        task.add_argument("--out", type=Path, help="新建一个报告目录")
        if name == "sweep":
            task.add_argument("--vary", action="append", required=True, metavar="参数路径=JSON数组")
    comp = sub.add_parser("compare", help="并列多个场景的结果与原始口径")
    comp.add_argument("scenarios", nargs="+", help="两个以上场景或配置文件")
    comp.add_argument("--out", type=Path, help="新建一个报告目录")
    web = sub.add_parser("serve", help="启动本机评估界面")
    web.add_argument("--port", type=int, default=0, help="端口（默认自动选择）")
    web.add_argument("--open", action="store_true", help="在默认浏览器打开")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from .web import serve

            if not 0 <= args.port <= 65535:
                raise ValueError("端口须为0至65535")
            serve(args.port, args.open)
            return 0
        if args.command == "examples":
            for path in sorted(EXAMPLES.glob("*.json")):
                cfg = load_json(path.read_text(encoding="utf-8"))
                print(f"{path.stem:28} {scenario_title(cfg)}")
            return 0
        if args.command == "predict":
            cfg = defaults()
            for key in (
                "model",
                "hardware",
                "stage",
                "cards",
                "context_tokens",
                "shared_prefix_tokens",
                "speculation",
                "acceptance",
                "draft_steps",
                "acceptance_mode",
                "quantization",
                "mega_kernel",
                "latency_target_ms",
                "monthly_rent_8_cards",
                "utilization",
            ):
                if getattr(args, key) is not None:
                    cfg[key] = getattr(args, key)
            if args.batches is not None:
                try:
                    loads = [Decimal(n.strip().lower().removeprefix("bs-")) for n in args.batches.split(",")]
                    if any(not n.is_finite() or not math.isfinite(n) or n <= 0 for n in loads):
                        raise ValueError
                    cfg["batches"] = [int(n) if n == n.to_integral_value() else float(n) for n in loads]
                except (InvalidOperation, ValueError, OverflowError):
                    raise ValueError("--batches 请填写逗号分隔的正整数或小数，例如 0.125,1,16") from None
                if any(Decimal(str(v)) != n for v, n in zip(cfg["batches"], loads)):
                    raise ValueError("--batches 的小数精度超出可保存范围")
            else:
                # Default fractions are powers of two; only offer whole-request loads.
                cfg["batches"] = [
                    n for n in cfg["batches"] if cfg["cards"] % n.as_integer_ratio()[1] == 0
                ]
            if (
                args.speculation is None
                and cfg["speculation"] not in PROFILES[cfg["model"]]["speculations"]
            ):
                cfg["speculation"] = "none"
            recipe = recipes_for(cfg).get(cfg.get("quantization", "auto"), {})
            if args.speculation is None and recipe.get("speculations") == ["none"]:
                cfg["speculation"] = "none"
            if args.stage == "prefill" and args.speculation is None:
                cfg["speculation"] = "none"
            if cfg["speculation"] == "none" and args.draft_steps is None:
                cfg["draft_steps"] = 0
            source = Path("prediction")
            result = evaluate(cfg)
        elif args.command == "compare":
            configs = [
                load_json(scenario_file(name).read_text(encoding="utf-8")) for name in args.scenarios
            ]
            source = Path("compare")
            result = compare(configs)
        else:
            source = scenario_file(args.scenario)
            cfg = load_json(source.read_text(encoding="utf-8"))
        if args.command == "run":
            result = evaluate(cfg)
        elif args.command == "sweep":
            axes = {}
            for spec in args.vary:
                path, eq, values = spec.partition("=")
                if not eq or not path or path in axes:
                    raise ValueError(f"无效或重复的扫描轴 {spec}")
                axes[path] = load_json(values)
            result = sweep(cfg, axes)
        default_dir = Path("runs") / (source.stem + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        report = dump_report(result, args.out or default_dir)
        print(result["title"])
        for key, value in result["summary"].items():
            if key == "batch_scope":
                value = VALUES[value]
            print(f"  {LABELS.get(key, key)}  {display(value, key)}")
        print(f"报告  {report.resolve()}")
    except (ValueError, OSError, RecursionError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
