"""Search deployments at specified request loads per physical card or per pool."""

import math
from decimal import Decimal
from functools import lru_cache

from . import prediction
from .deepinfer_reference import reference_data
from .execution_options import QUANTIZATIONS, execution_layout_allowed, recipes_for, validate_execution_options
from .model_registry import PROFILES, validate_model_options

CURVE = "逐 batch 最优配置"
CANDIDATES = "候选切分"
STAGES = ("decode", "prefill")
STRATEGIES = ("none", "mtp", "dspark", "dflash")
ATTENTION_TPS = (1, 2, 4, 8)


def positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} 须为正整数")
    return value


def finite_number(value, name):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} 须为有限数")
    return value


def global_batch(value, scope, cards):
    """Convert a decimal per-card load into an exact whole number of requests."""
    if scope == "global":
        return positive_integer(value, "全局 batch")
    if finite_number(value, "单卡 batch") <= 0:
        raise ValueError("单卡 batch 须大于 0")
    numerator, denominator = Decimal(str(value)).as_integer_ratio()
    requests, remainder = divmod(numerator * cards, denominator)
    if remainder:
        raise ValueError(f"单卡 batch {value} 乘以 {cards} 张物理卡后须为整数个请求")
    return requests


def normalize(config):
    request = dict(config)
    for name, options in (
        ("model", prediction.MODELS),
        ("hardware", prediction.HARDWARE),
        ("stage", STAGES),
    ):
        value = request.get(name)
        if not isinstance(value, str) or value not in options:
            raise ValueError(f"{name} 可选 {'、'.join(options)}")
    positive_integer(request.get("cards"), "cards")
    positive_integer(request.get("context_tokens"), "context_tokens")
    # Scenarios saved before the per-card input existed specify whole-pool loads.
    scope = request.get("batch_scope", "global")
    if scope not in ("per_card", "global"):
        raise ValueError("batch_scope 可选 per_card、global")
    request["batch_scope"] = scope
    batches = request.get("batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("batches 须为非空并发列表")
    request["global_batches"] = sorted(
        {global_batch(batch, scope, request["cards"]) for batch in batches}
    )
    request["batches"] = sorted(set(batches))
    target = request.get("latency_target_ms")
    if target is not None:
        if finite_number(target, "latency_target_ms") <= 0:
            raise ValueError("latency_target_ms 须为正数")
    request["latency_target_ms"] = target
    monthly = request.get("monthly_rent_8_cards")
    if monthly is not None and finite_number(monthly, "monthly_rent_8_cards") < 0:
        raise ValueError("monthly_rent_8_cards 须为非负金额")
    utilization = finite_number(request.get("utilization", 0.5), "utilization")
    if not 0 < utilization <= 1:
        raise ValueError("utilization 须大于0且不超过1")
    request.update(monthly_rent_8_cards=monthly, utilization=utilization)
    request["rent_per_card_day"] = monthly / (8 * 30) if monthly is not None else None
    budget = finite_number(request.get("memory_budget_fraction", 0.90), "memory_budget_fraction")
    if not 0 < budget <= 1:
        raise ValueError("memory_budget_fraction 应大于0且不超过1")
    request["memory_budget_fraction"] = budget
    strategy = request.get("speculation", "none")
    if strategy not in STRATEGIES:
        raise ValueError("speculation 可选 " + "、".join(STRATEGIES))
    if request["stage"] == "prefill" or strategy == "none":
        request.update(speculation="none", acceptance=0.0, draft_steps=0)
    else:
        acceptance = finite_number(request.get("acceptance"), "acceptance")
        if not 0 <= acceptance <= 1:
            raise ValueError("acceptance 须为0至1之间的逐步接收概率")
        positive_integer(request.get("draft_steps"), "draft_steps")
        request["speculation"] = strategy
    validate_model_options(request)
    validate_execution_options(request)
    request["shared_prefix_tokens"] = prediction.shared_prefix_length(request)
    return request


def replica_counts(batch, limit):
    """Test the first replica count in each distinct ceil(batch/replicas) interval."""
    replicas = 1
    while replicas <= min(limit, batch):
        peak_batch = (batch - 1) // replicas + 1
        yield replicas, peak_batch
        if peak_batch == 1:
            break
        replicas = (batch - 1) // (peak_batch - 1) + 1


def layouts(request):
    """EP and attention TP/DP share ranks within a replica; replicas occupy disjoint cards."""
    hardware = prediction.HARDWARE[request["hardware"]]
    die_per_card = hardware.ranks_per_card
    max_ranks = min(PROFILES[request["model"]]["experts"], request["cards"] * die_per_card)
    for ep in range(die_per_card, max_ranks + 1, die_per_card):
        for tp in ATTENTION_TPS:
            if execution_layout_allowed(request, ep, hardware.domain_ranks, tp) and prediction.compatible_layout(
                request["model"], request["hardware"], ep, tp, request["speculation"]
            ):
                yield ep, tp, ep // die_per_card


def empty_row(batch, cards, status):
    return {
        "batch_per_card": batch / cards,
        "global_batch": batch,
        # Keep the whole-pool integer field for consumers of earlier JSON exports.
        "batch": batch,
        "status": status,
        "latency_ms": None,
        "tpot_ms": None,
        "ttft_ms": None,
        "tokens_per_s_per_card": None,
        "user_tokens_per_s": None,
        "daily_mtokens_per_card": None,
        "cost_cny_per_mtoken": None,
        "ep": None,
        "tp": None,
        "dp": None,
        "replicas": None,
        "replica_batch": None,
        "used_cards": None,
        "idle_cards": None,
        "peak_gb_per_rank": None,
        "budget_gb_per_rank": None,
        "slo_met": None,
    }


def candidate(request, batch, ep, tp, replicas, replica_batch, replica_cards, point):
    stage = request["stage"]
    physical_cards = request["cards"]
    peak = point["memory_gb_rank"]
    budget = point["capacity_gb_rank"]
    fits = peak <= budget
    row = empty_row(batch, physical_cards, "ok" if fits else "out_of_memory")
    used = replicas * replica_cards
    row.update(
        ep=point.get("expert_parallel_ranks", ep),
        replica_cards=replica_cards,
        tp=tp,
        dp=ep // tp,
        replicas=replicas,
        replica_batch=replica_batch,
        used_cards=used,
        idle_cards=physical_cards - used,
        peak_gb_per_rank=peak,
        budget_gb_per_rank=budget,
    )
    for key in ("quantization_resolved", "mega_kernel_resolved", "host_engram_gb_node", "evidence", "source", "hardware_label"):
        if key in point:
            row[key] = point[key]
    if not fits:
        return row
    latency = point["latency_ms"]
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError("模型预测的时延须为有效正数")
    per_request = request["context_tokens"] if stage == "prefill" else 1
    # All active requests contribute to this synchronized batch. Spare ranks and unused cards
    # remain in the denominator. latency is normalized TPOT for decode, full prompt time for P.
    throughput = batch * per_request * 1000.0 / latency / physical_cards
    target = request["latency_target_ms"]
    daily_mtokens = throughput * 86400 * request["utilization"] / 1_000_000
    rent = request["rent_per_card_day"]
    row.update(
        latency_ms=latency,
        tpot_ms=latency if stage == "decode" else None,
        ttft_ms=latency if stage == "prefill" else None,
        tokens_per_s_per_card=throughput,
        user_tokens_per_s=1000 / latency if stage == "decode" else None,
        daily_mtokens_per_card=daily_mtokens,
        cost_cny_per_mtoken=rent / daily_mtokens if rent is not None else None,
        slo_met=(latency <= target) if target is not None else None,
    )
    for key in ("target_ms", "draft_ms", "tokens_per_step", "verify_positions", "step_ms",
                "analytical_target_ms", "analytical_draft_ms", "analytical_latency_ms", "target_moe_ms",
                "draft_moe_ms", "analytical_target_moe_ms", "analytical_draft_moe_ms",
                "target_routed_expert_bytes_rank"):
        if key in point:
            row[key] = point[key]
    return row


def order_key(row):
    """The secondary objectives fix ties without reporting hardware resources as free."""
    return (
        -row["tokens_per_s_per_card"],
        row["used_cards"],
        row["peak_gb_per_rank"],
        row["tp"],
        row["ep"],
    )


def evaluate(config):
    request = normalize(config)
    available_layouts = list(layouts(request))

    @lru_cache(maxsize=None)
    def predict(ep, tp, local_batch):
        return prediction.model_point(request, ep, tp, local_batch)

    winners, representatives = [], []
    methods = set()
    for batch in request["global_batches"]:
        best = None
        nearest = None
        feasible_count, candidate_count = 0, 0
        for ep, tp, replica_cards in available_layouts:
            best_here = None
            nearest_here = None
            count_here, feasible_here = 0, 0
            for replicas, local_batch in replica_counts(batch, request["cards"] // replica_cards):
                if request["quantization"] == "nvfp4" and local_batch > prediction.NVFP4_MAX_SEQUENCES:
                    continue
                point = predict(ep, tp, local_batch)
                if point.get("method"):
                    methods.add(point["method"])
                row = candidate(request, batch, ep, tp, replicas, local_batch, replica_cards, point)
                count_here += 1
                if row["status"] == "ok":
                    feasible_here += 1
                    if best_here is None or order_key(row) < order_key(best_here):
                        best_here = row
                elif nearest_here is None or row["peak_gb_per_rank"] < nearest_here["peak_gb_per_rank"]:
                    nearest_here = row
            candidate_count += count_here
            feasible_count += feasible_here
            if best_here is not None:
                if best is None or order_key(best_here) < order_key(best):
                    best = best_here
            elif nearest_here is not None:
                if nearest is None or nearest_here["peak_gb_per_rank"] < nearest["peak_gb_per_rank"]:
                    nearest = nearest_here
            representative = best_here if best_here is not None else nearest_here
            if representative is not None:
                representatives.append(
                    {**representative, "candidate_count": count_here, "feasible_count": feasible_here}
                )
        if best is None:
            best = empty_row(batch, request["cards"], "out_of_memory" if candidate_count else "no_layout")
            if nearest is not None:
                best["peak_gb_per_rank"] = nearest["peak_gb_per_rank"]
                best["budget_gb_per_rank"] = nearest["budget_gb_per_rank"]
        winners.append({**best, "candidate_count": candidate_count, "feasible_count": feasible_count})

    feasible_points = [row for row in winners if row["status"] == "ok"]
    best_across_batches = min(feasible_points, key=order_key, default=None)
    within_target = [row for row in feasible_points if row["slo_met"] is True]
    best_in_target = min(within_target, key=order_key, default=None)
    recommended = []
    if best_across_batches is not None:
        recommended.append({"选择依据": "扫描范围内最高吞吐", **best_across_batches})
    if best_in_target is not None:
        recommended.append({"选择依据": "时延达标的最高吞吐", **best_in_target})

    summary = {
        key: request[key]
        for key in (
            "model",
            "hardware",
            "stage",
            "cards",
            "batch_scope",
            "context_tokens",
            "shared_prefix_tokens",
            "speculation",
            "draft_steps",
            "acceptance",
            "acceptance_mode",
            "quantization",
            "mega_kernel",
            "latency_target_ms",
            "memory_budget_fraction",
            "monthly_rent_8_cards",
            "rent_per_card_day",
            "utilization",
        )
    }
    summary.update(
        batch_count=len(winners),
        feasible_batches=len(feasible_points),
        peak_tps_per_card=best_across_batches["tokens_per_s_per_card"] if best_across_batches else None,
        peak_batch=best_across_batches["batch"] if best_across_batches else None,
        peak_batch_per_card=best_across_batches["batch_per_card"] if best_across_batches else None,
        model_name=prediction.MODELS[request["model"]],
    )
    if request["stage"] == "decode" and feasible_points and "tokens_per_step" in feasible_points[0]:
        summary["tokens_per_step"] = feasible_points[0]["tokens_per_step"]
    if request["latency_target_ms"] is not None:
        summary["slo_best_tps_per_card"] = (
            best_in_target["tokens_per_s_per_card"] if best_in_target else None
        )
        summary["slo_best_batch"] = best_in_target["batch"] if best_in_target else None
        summary["slo_best_batch_per_card"] = best_in_target["batch_per_card"] if best_in_target else None
    notes = [
        "单卡 batch 表示每张预算物理卡分摊的并发请求数。全池并发 = 单卡 batch × 物理卡数。各并发点按全池实际请求数搜索单卡吞吐最高的切分。",
        "枚举均匀 EP 分片、域内 Attention TP1/2/4/8、每副本 Attention DP = EP ÷ TP，以及卡预算内的同构独立副本数。PP、跨域 TP 与异构副本组合未建模。",
        "并发尽量均分给独立副本，时延取最忙副本。剩余卡和空闲资源照计入全部物理卡分母，分子使用实际全局 batch。",
        "同一 EP/TP 下最忙副本并发相同的方案只评一次，并保留用卡最少者。吞吐相同依次取用卡少、峰值显存低、TP 小的配置。",
        "单卡日产量（百万 token）= 单卡吞吐 × 86,400 × 全天可售利用率 ÷ 1,000,000。单卡日租按每8卡月租 ÷ 8 ÷ 30 计算，每百万 token 的租金成本等于单卡日租除以该日产量。Decode 以输出计量，Prefill 以输入计量。",
        "候选切分表列出每个 batch 下各 EP/TP 最佳副本数以及可行数。全组超预算时列出该切分最低所需显存。",
        "显存按最忙 rank 与可用预算比较。SLO 使用 ≤ 指定毫秒数。超出目标的可行预测点保留在曲线上。",
    ]
    ep64_us = prediction.HARDWARE[request["hardware"]].ep64_phase_floor_us
    if ep64_us and request["quantization"] != "nvfp4":
        summary["ep64_phase_floor_us"] = ep64_us
        notes.append(
            f"每个副本的 EP 超过 8 时，Dispatch 和 Combine 的单次拓扑下限均为 {ep64_us:g} μs × EP / 64。"
            f"EP64 各 {ep64_us:g} μs，EP128 各 {ep64_us * 2:g} μs。启动和传输开销可使预测耗时高于下限。"
        )
    if request["quantization"] != "auto":
        recipe = recipes_for(request)[request["quantization"]]
        notes.append(QUANTIZATIONS[request["quantization"]] + "。" + recipe["note"])
        notes.append("量化依据 " + recipe["source"])
    notes.extend(sorted(methods))
    profile = PROFILES[request["model"]]
    if "source" in profile:
        notes.extend(
            ["模型配置 " + profile["source"], "本报告按文本主干算子和设备系数预测时延、吞吐与显存。"]
        )
        if request["model"].startswith("kimi-"):
            notes.append("权重索引 " + profile["weights_index"])
            if request["quantization"] == "auto" and request["hardware"] not in ("GB200", "GB300"):
                notes.append(
                    "Kimi 专家权重按 MXFP4 压缩驻留，假设运行时可边读边解包至 BF16 计算。实际后端是否支持及其开销需上机校准。"
                )
            if request["speculation"] != "none":
                from .kimi_draft import DRAFTERS

                draft = DRAFTERS[request["model"], request["speculation"]]
                notes.append("社区草稿权重 " + draft.checkpoint)
                if (
                    request["model"] == "kimi-k3"
                    and request["speculation"] == "dspark"
                    and request["context_tokens"] > 65_536
                ):
                    notes.append(
                        "此 K3 DSpark 草稿的公开训练长度为 65,536；更长上下文的接受概率采用输入假设。"
                    )
        elif request["model"] == "longcat-2.0":
            precision = prediction.HARDWARE[request["hardware"]].precision
            index = "int8_index" if precision == "INT8" else "fp8_index"
            notes.append("部署权重索引 " + profile[index])
    if request["stage"] == "decode" and request["speculation"] != "none":
        notes.append(
            "p 是 K 个固定草稿位置中平均接受的比例。每轮含一个主模型保底输出，期望输出为 1 + K × p。"
            if request["acceptance_mode"] == "per_position" else
            "p 为前序候选均已接受时下一个候选通过的条件概率，K 为草稿步数。每轮期望输出为 1 + p + … + pᴷ。"
        )
    if request["stage"] == "decode":
        notes.append(
            "Decode 在指定上下文位置评估。TPOT = 每轮耗时 ÷ 每请求每轮有效输出，单卡输出吞吐 = 单卡 batch × 1000 ÷ TPOT_ms。"
        )
    else:
        notes.append(
            "Prefill 处理整批冷输入，计算到首 token 的模型时间。单卡输入吞吐 = 单卡 batch × 输入长度 × 1000 ÷ TTFT_ms。排队、网络与上游服务时间需单独测量。"
        )
    tables = {CURVE: winners, "扫描范围内的推荐运行点": recommended, CANDIDATES: representatives}
    reference = reference_data(request["hardware"]) if request["model"] == prediction.DEEPSEEK else None
    if reference:
        stage = request["stage"]
        benchmark = reference[stage]
        is_proxy = reference["hardware_proxy"]
        summary["reference_hardware"] = reference["hardware_label"] + ("（GB 系列代理）" if is_proxy else "")
        summary["reference_source"] = benchmark["source"]
        conditions = benchmark["conditions"]
        summary["reference_conditions"] = conditions
        if stage == "decode":
            notes.append("DeepInfer 离线 Decode 图采用单副本 EP64 / DP64 / TP1、128 Ki 上下文（126,976 token 共享前缀）、固定 DSpark 3 步、平均接受比例 75%、每步输出 3.25。只有匹配的单副本时延使用原图或区间插值；吞吐与租金按当前卡池重新核算。")
        else:
            notes.append("DeepInfer Prefill 图的吞吐按非缓存输入 token 计量，时延是分块调度的单步时间。当前预测曲线计算整批冷输入的 TTFT。")
        notes.append("DeepInfer 原始图（离线读图近似值） " + benchmark["source"])
        tables["DeepInfer 官方参照"] = [
            {**row, "hardware_label": reference["hardware_label"], "source": benchmark["source"]}
            for row in benchmark["points"]
        ]
    if request["shared_prefix_tokens"]:
        notes.append("共享的历史前缀在每个 Attention DP rank 内保留一份。容量按 890 字节/历史 token 估算，滑窗和草稿缓存仍按请求计。解析时延按原上下文长度计算。")
    if request["quantization"] == "nvfp4":
        notes[1] = "NVIDIA NVFP4 配方使用四卡 TP4，专家张量在四个 rank 间切分，专家并行 EP1、Attention DP1。搜索按四卡独立副本分配预算，每副本最多 128 个并发请求。"
    return {
        "title": request.get("title", "模型并行配置寻优"),
        "summary": summary,
        "tables": tables,
        "notes": notes,
    }
