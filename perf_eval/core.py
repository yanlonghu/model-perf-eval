"""Scenario evaluation and reproducible parameter sweeps."""

import copy
import hashlib
import itertools
import json
import math
import re
from importlib import import_module
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = Path(__file__).resolve().parent / "presets"
if not EXAMPLES.is_dir():
    EXAMPLES = ROOT / "examples"
ENGINES = {
    "optimizer": "optimizer",
    "theory": "theory",
    "glm": "glm",
    "measured": "measured",
    "transformer": "transformer",
    "pipeline": "pipeline",
}
OPTIONS = {
    "optimizer": "model hardware stage cards context_tokens shared_prefix_tokens quantization mega_kernel speculation acceptance_mode acceptance draft_steps batch_scope batches latency_target_ms memory_budget_fraction monthly_rent_8_cards utilization",
    "theory": "model hardware ep attention_tp context_tokens requests_per_card scan_max_requests verify_tokens draft_tokens accepted_tokens_per_step kv_bytes_per_request memory_budget_fraction slo_ms hardware_overrides economics",
    "glm": "model assumptions draft context output_tokens max_batch mode tp slo_ms batch_candidates utilization devices hardware_overrides prefill",
    "measured": "stage finance hit_rates cache_model latency_target samples",
    "transformer": "model hardware workload source",
    "pipeline": "prefill decode kv_link input_tokens output_tokens input_cache_hit_rate saleable_utilization first_token_by_prefill tariffs source",
}


def load_json(text):
    def reject(x):
        raise ValueError(f"JSON 不支持数值 {x}")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"JSON 字段重复：{key}")
            obj[key] = value
        return obj

    return json.loads(text, parse_constant=reject, object_pairs_hook=unique)


def scenario_file(name):
    path = Path(name)
    if path.is_file():
        return path
    if name == path.name:
        preset = EXAMPLES / (name if name.endswith(".json") else name + ".json")
        if preset.is_file():
            return preset
    raise ValueError(f"找不到场景 {name}，可用 examples 命令查看内置场景")


def scenario_title(config):
    """Expand top-level scalar field references in a report title."""

    def replace(match):
        field = match.group(1)
        value = config.get(field)
        if not isinstance(value, (str, int, float)):
            raise ValueError(f"场景标题引用了不存在或非标量的字段 {field}")
        return str(value)

    return re.sub(r"\{([a-zA-Z_][a-zA-Z_0-9]*)\}", replace, config["title"])


def evaluate(config):
    if not isinstance(config, dict):
        raise ValueError("场景须为 JSON 对象")
    kind = config.get("kind")
    if not isinstance(kind, str) or kind not in ENGINES:
        raise ValueError("kind 应选 " + " / ".join(ENGINES))
    if not isinstance(config.get("title"), str) or not config["title"].strip():
        raise ValueError("title 须为非空场景名")
    unknown = set(config) - {"kind", "title"} - set(OPTIONS[kind].split())
    if unknown:
        raise ValueError(f"场景 {kind} 存在未识别的字段：" + "、".join(sorted(unknown)))
    encoded = json.dumps(
        config, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    module = import_module("." + ENGINES[kind], __package__)
    try:
        report = module.evaluate(copy.deepcopy(config))
        if "economics" in config:
            if kind != "theory":
                raise ValueError("economics 为 DeepSeek 理论 Decode 的选配字段")
            from .economics import attach_decode_costs

            attach_decode_costs(report, config["economics"])
    except KeyError as exc:
        raise ValueError(f"缺少字段或字段值不支持：{exc}") from None
    except (TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"场景参数无效：{exc}") from None
    for field in ("title", "summary", "tables", "notes"):
        if field not in report:
            raise RuntimeError(f"{kind} 缺少结果字段 {field}")
    report["title"] = scenario_title(config)
    report["meta"] = {
        "engine": kind,
        "version": __version__,
        "config_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
    }
    report["config"] = copy.deepcopy(config)
    json.dumps(report, allow_nan=False)
    return report


def replace_field(config, path, value):
    parts = path.split(".")
    node = config
    for i, key in enumerate(parts):
        if isinstance(node, list) and key.isdecimal() and int(key) < len(node):
            key = int(key)
        elif not isinstance(node, dict) or key not in node:
            raise ValueError(f"场景中不存在路径 {path}")
        if i == len(parts) - 1:
            node[key] = value
        else:
            node = node[key]


def sweep(base, axes):
    if not axes or any(not isinstance(values, list) or not values for values in axes.values()):
        raise ValueError("每条扫描轴需要非空 JSON 数组")
    if math.prod(len(v) for v in axes.values()) > 512:
        raise ValueError("单次扫描最多512个组合，请缩小扫描范围")
    variants, summary = [], []
    for values in itertools.product(*axes.values()):
        variant = copy.deepcopy(base)
        selected = dict(zip(axes, values))
        for field, value in selected.items():
            replace_field(variant, field, value)
        report = evaluate(variant)
        variants.append({"parameters": selected, "result": report})
        summary.append({**{f"参数 {k}": v for k, v in selected.items()}, **report["summary"]})
    return {
        "title": "参数扫描 · " + " × ".join(axes),
        "summary": {"组合数": len(variants)},
        "tables": {"扫描结果": summary},
        "notes": ["完整 JSON 含每个组合的输入参数、配置指纹和详细结果。"],
        "config": base,
        "axes": axes,
        "variants": variants,
        "meta": {"engine": "sweep", "version": __version__},
    }


def compare(configs):
    """Stack evaluation records with their original evidence, stage and units."""
    if not 2 <= len(configs) <= 32:
        raise ValueError("场景对比需要2至32个配置")
    from .hardware_compare import attach_hardware_comparison

    reports = []
    for i, config in enumerate(configs, 1):
        try:
            reports.append(evaluate(config))
        except ValueError as exc:
            raise ValueError(f"方案 {i}：{exc}") from exc
    tables = {}
    detail_names = {
        "optimizer": "逐 batch 最优配置",
        "theory": "按TPOT筛选",
        "glm": "首末 token SLO",
        "measured": "单卡归一与延迟目标",
        "pipeline": "收支情景",
        "transformer": "显存",
    }
    for report in reports:
        kind = report["meta"]["engine"]
        prefix = {"场景": report["title"]}
        if kind == "measured":
            prefix["阶段"] = report["config"]["stage"]
        tables.setdefault(kind + " · 摘要", []).append({**prefix, **report["summary"]})
        detail = detail_names[kind]
        tables.setdefault(kind + " · " + detail, []).extend(
            {**prefix, **row} for row in report["tables"][detail]
        )
    comparison = {
        "title": "场景对比",
        "summary": {"场景数": len(reports)},
        "tables": tables,
        "config": configs,
        "notes": [
            "每组保留原场景的阶段、卡数和延迟口径。比较吞吐前请核对输入长度、并发、切分、精度和投机策略。",
            "完整 JSON 含每组输入、来源和组件明细。",
        ],
        "variants": reports,
        "meta": {"engine": "compare", "version": __version__},
    }
    attach_hardware_comparison(comparison)
    return comparison
