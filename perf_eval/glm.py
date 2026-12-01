"""GLM-5.4 conditional decode estimates with an independent token-end SLO check."""

from dataclasses import asdict, fields, replace
from itertools import chain
import math

from .glm_kernel import Assumptions, Draft, HARDWARE, Kernel, Model
from .glm_pd import Prefill, pd_rows


CONFIG_URL = "https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json"


def positive_int(x, name):
    if type(x) is not int or x < 1:
        raise ValueError(f"{name} 须为正整数")
    return x


def positive(x, name, zero=False):
    if (
        isinstance(x, bool)
        or not isinstance(x, (float, int))
        or not math.isfinite(x)
        or (x < 0 if zero else x <= 0)
    ):
        raise ValueError(f"{name} 须为有效的{'非负' if zero else '正'}数")


def configured(default, values, zero_fields=()):
    if not isinstance(values, dict):
        raise ValueError(f"{type(default).__name__} 参数须为对象")
    allowed = {f.name: f for f in fields(default)}
    for key, val in values.items():
        if key not in allowed:
            raise ValueError(f"{type(default).__name__} 未知字段 {key}")
        if key == "precision":
            if not isinstance(val, str) or not val.strip():
                raise ValueError("precision 须为非空精度标签")
        elif allowed[key].type is int:
            if type(val) is not int or val < (0 if key in zero_fields else 1):
                raise ValueError(f"{key} 须为有效整数")
        else:
            positive(val, key, key in zero_fields)
    return replace(default, **values)


def series(x, name):
    if not isinstance(x, list) or not x:
        raise ValueError(f"{name} 须为非空列表")
    return x


def projected_point(hardware, begin, end):
    return {
        "hardware": hardware,
        "batch": begin["batch"],
        "tp": begin["tp"],
        "dp": begin["dp"],
        "start_tpot_ms": begin["tpot_ms"],
        "end_tpot_ms": end["tpot_ms"],
        "start_card_tps": begin["card_tps"],
        "end_card_tps": end["card_tps"],
        "card_tps": min(begin["card_tps"], end["card_tps"]),
        "peak_memory_gb_rank": max(begin["memory_gb_rank"], end["memory_gb_rank"]),
    }


def pareto(candidates):
    """Monotonically rising throughput vs worst endpoint TPOT, memory already checked."""
    ordered = sorted(
        candidates, key=lambda p: (max(p["start_tpot_ms"], p["end_tpot_ms"]), -p["card_tps"])
    )
    best = []
    for p in ordered:
        if not best or p["card_tps"] > best[-1]["card_tps"]:
            best.append(p)
    return best


def evaluate(config):
    m = configured(
        Model(), config.get("model", {}), {"dense_layers", "index_layers", "repeat_moe_layers", "shared"}
    )
    a = configured(
        Assumptions(),
        config.get("assumptions", {}),
        {"overlap", "tp_start_us", "local_ep_start_us", "remote_ep_start_us"},
    )
    dr = configured(Draft(), config.get("draft", {}))
    context = positive_int(config.get("context", 131072), "context")
    output = positive_int(config.get("output_tokens", 1024), "output_tokens")
    max_batch = positive_int(config.get("max_batch", 4096), "max_batch")
    mode = config.get("mode", "dspark")
    if mode not in ("dspark", "ar"):
        raise ValueError("mode 支持 dspark、ar")
    speculative = mode == "dspark"
    if (
        m.dense_layers > m.layers
        or m.index_layers > m.layers
        or m.repeat_moe_layers > m.layers - m.dense_layers
    ):
        raise ValueError("dense、index 与重复 MoE 层数须与物理层数一致")
    if (
        m.topk > m.experts
        or m.experts % a.ranks
        or (speculative and (dr.topk > dr.experts or dr.experts % a.ranks))
    ):
        raise ValueError("路由 topk 须 ≤ 专家数，主模型及启用的草稿模型专家数须能整除 EP ranks")
    if (
        max(
            a.compute_efficiency,
            a.hbm_efficiency,
            a.link_efficiency,
            a.memory_budget,
            a.overlap,
            dr.acceptance,
        )
        > 1
    ):
        raise ValueError("效率、接受率、显存占比及重叠系数须 ≤ 1")
    tps = series(config.get("tp", [1, 2, 4, 8]), "tp")
    for tp in tps:
        positive_int(tp, "tp")
        if a.ranks % tp or m.h % tp:
            raise ValueError("TP 须同时整除 ranks 和 attention heads")
    slos = series(config.get("slo_ms", [5, 10, 20, 30]), "slo_ms")
    for slo in slos:
        positive(slo, "slo_ms")
    if "batch_candidates" in config:
        candidates = series(config["batch_candidates"], "batch_candidates")
        batch_ranges = [sorted({positive_int(b, "batch_candidates") for b in candidates})]
    else:
        batch_ranges = [range(1, min(a.ranks, max_batch + 1)), range(a.ranks, max_batch + 1, a.ranks)]
    utilization = config.get("utilization", 0.5)
    positive(utilization, "utilization")
    if utilization > 1:
        raise ValueError("utilization 须 ≤ 1")
    hardware_names = series(config.get("devices", list(HARDWARE)), "devices")
    overrides = config.get("hardware_overrides", {})
    if not isinstance(overrides, dict) or set(overrides) - set(HARDWARE):
        raise ValueError("hardware_overrides 须使用已知设备名称")
    if any(not isinstance(name, str) or name not in HARDWARE for name in hardware_names):
        raise ValueError("devices 支持 " + "、".join(HARDWARE))
    prefill = (
        configured(Prefill(), config["prefill"], {"workspace_gb_rank"}) if "prefill" in config else None
    )
    if prefill and prefill.gather_reuse < 1:
        raise ValueError("gather_reuse 须 ≥ 1")
    if prefill and prefill.slo_ms not in slos:
        slos = [*slos, prefill.slo_ms]
    prefill_results, deployment = [], []
    minimum = []
    frontiers = []
    results = []
    components = []
    devices = []
    for name in dict.fromkeys(hardware_names):
        hw = configured(
            HARDWARE[name], overrides.get(name, {}), {"floor_us", "monthly_8_card_cny", "ep64_phase_floor_us"}
        )
        if a.ranks % hw.ranks_per_card:
            raise ValueError("ranks 须为每物理卡 rank 数的整数倍")
        devices.append({"hardware": name, **asdict(hw), "pool_cards": a.ranks // hw.ranks_per_card})
        valid = []
        samples = {}
        for tp in sorted(set(tps)):
            kernel = Kernel(m, hw, a, dr, tp)
            for batch in chain.from_iterable(batch_ranges):
                # Memory increases monotonically with batch and context for fixed TP.
                if (
                    kernel.memory(batch, context + output - 1, speculative)["memory_gb_rank"]
                    > hw.memory_gb * a.memory_budget
                ):
                    break
                begin = kernel.point(batch, context, speculative)
                end = begin if output == 1 else kernel.point(batch, context + output - 1, speculative)
                valid.append(projected_point(name, begin, end))
                samples[(tp, batch)] = (begin, end)
        curve = pareto(valid)
        frontiers.extend(curve)
        minimum.append(
            {
                "hardware": name,
                "status": "fits_memory" if curve else "out_of_memory",
                "min_start_tpot_ms": min((p["start_tpot_ms"] for p in valid), default=None),
                "min_end_tpot_ms": min((p["end_tpot_ms"] for p in valid), default=None),
                "memory_feasible_points": len(valid),
            }
        )
        selected = set()
        for slo in sorted(set(slos)):
            choice = next(
                (p for p in reversed(curve) if max(p["start_tpot_ms"], p["end_tpot_ms"]) <= slo), None
            )
            row = {
                "hardware": name,
                "slo_ms": slo,
                "status": "no_feasible_point",
                "batch": None,
                "tp": None,
                "dp": None,
                "start_tpot_ms": None,
                "end_tpot_ms": None,
                "start_card_tps": None,
                "end_card_tps": None,
                "card_tps": None,
                "peak_memory_gb_rank": None,
                "cost_cny_per_m": None,
            }
            if choice:
                row.update(choice, status="pass")
                day_tokens = choice["card_tps"] * 86400 * utilization
                row["cost_cny_per_m"] = (
                    hw.monthly_8_card_cny / (8 * 30) * 1e6 / day_tokens
                    if hw.monthly_8_card_cny is not None else None
                )
                selected.add((choice["tp"], choice["batch"]))
            results.append(row)
        if prefill:
            winner = next(
                (
                    r
                    for r in results
                    if r["hardware"] == name and r["slo_ms"] == prefill.slo_ms and r["status"] == "pass"
                ),
                None,
            )
            p_row, pd_row = pd_rows(name, m, hw, a, dr, context, output, utilization, prefill, winner)
            prefill_results.append(p_row)
            deployment.append(pd_row)
        if curve:
            selected.add((curve[0]["tp"], curve[0]["batch"]))
        for key in sorted(selected):
            for label, point in zip(("start", "end"), samples[key]):
                components.append({"hardware": name, "endpoint": label, **point})
    summary = {
        "physical_layers": m.layers,
        "logical_layers": m.layers + m.repeat_moe_layers,
        "target_timing_groups": 2 * (m.layers + m.repeat_moe_layers) + 1,
        "mode": mode,
        "verify_positions": dr.tokens + 1 if speculative else 1,
        "output_tokens_per_round": dr.tokens * dr.acceptance if speculative else 1.0,
        "context_start": context,
        "context_end": context + output - 1,
        "decode_pool_ranks": a.ranks,
        "utilization": utilization,
        "device_count": len(devices),
        "eligible_slo_rows": sum(x["status"] == "pass" for x in results),
    }
    other_tables = {"冷启动 Prefill": prefill_results, "独立 P、D 池容量": deployment} if prefill else {}
    return {
        "kind": "glm",
        "title": config.get("title", "GLM-5.4 Decode 条件估算"),
        "summary": summary,
        "tables": {
            "首末 token SLO": results,
            "可行最短 TPOT": minimum,
            "吞吐前沿": frontiers,
            "入选点分解": components,
            "设备假设": devices,
            **other_tables,
        },
        "notes": [
            "条件仿真。GLM-5.4 重复执行中间层，未披露的隐藏维度、IndexShare、草稿结构按代理参数估算。",
            "EP 覆盖全部 decode ranks；TP 只切 attention / dense FFN。单卡吞吐分母为整个 decode 池的物理卡数。",
            "每层两个计时下限，另计输出头。最忙 attention 副本承载 ceil(batch/DP) 个请求，低并发估算全池最忙专家 rank。",
            "SLO 要求同一 TP 与 batch 在起始及末 token 的 TPOT 与显存均达标。card_tps 与成本使用较慢端吞吐。",
            "Decode SLO 表仅计 D 卡租，P/D 表计两个独立池卡租，每月按 30 天。",
            *(
                [
                    "P 池按冷启动全量提示词、每 rank 一条请求、TP1 分块预填充。首 token 由 P 生成，每请求传一次完整提示 KV。"
                ]
                if prefill
                else []
            ),
            "GLM-5.4 使用公开 GLM-5.3 骨架作近似，重复层和草稿网络为可调假设。",
            CONFIG_URL,
        ],
    }
