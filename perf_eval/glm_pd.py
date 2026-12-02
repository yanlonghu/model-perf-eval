"""Cold prefill for the GLM MLA/IndexShare example; time in seconds."""

from dataclasses import dataclass
import math

from .glm_kernel import Kernel, hot_rank_routes


@dataclass(frozen=True)
class Prefill:
    chunk_tokens: int = 1024
    gather_reuse: float = 1
    kv_link_gb_s: float = 50
    workspace_gb_rank: float = 2
    slo_ms: float = 10


def capped_visits(length, cap):
    ramp = min(length, cap)
    return ramp * (ramp + 1) / 2 + (length - ramp) * cap


def prefill_pool(m, hw, a, dr, length, p, *, batch=None, tp=1, route_load=hot_rank_routes, routed_cost=None):
    """Cold, synchronized prompt batch. By default one prompt per rank and TP1."""
    batch = a.ranks if batch is None else batch
    group_requests = math.ceil(batch / (a.ranks // tp))
    k = Kernel(m, hw, a, dr, tp=tp, route_load=route_load, routed_cost=routed_cost)
    moe_layers = m.layers - m.dense_layers + m.repeat_moe_layers
    timing = dict(attention_s=0.0, dense_s=0.0, moe_s=0.0, head_s=0.0)
    for start in range(0, length, p.chunk_tokens):
        end = min(length, start + p.chunk_tokens)
        chunk = end - start
        t = chunk * group_requests
        visits = capped_visits(end, m.index_topk) - capped_visits(start, m.index_topk)
        window = capped_visits(end, m.window) - capped_visits(start, m.window)
        visits *= group_requests
        window *= group_requests
        visible = (start + 1 + end) / 2
        proj = k.work(
            2 * t * k.attn,
            k.attn * hw.main_weight_bytes + t * (4 * m.d + 2 * (m.kv + m.rope)),
            hw.main_tflops,
        )
        norm = k.work(t * m.d * 20, t * m.d * 12, hw.bf16_tflops)
        index_flops = 2 * t * (k.index + m.index_heads * m.index_dim * visible)
        index_io = (group_requests * math.ceil(chunk / 64) * visible + t) * (m.index_dim + 4)
        index = k.work(index_flops, k.index_bytes + index_io, hw.index_tflops)
        for layers, selected, idx in [
            (m.layers - m.index_layers, visits, 0.0),
            (m.index_layers, visits, index),
            (m.repeat_moe_layers, visits + window, 0.0),
        ]:
            flops = 2 * (m.h / tp) * (m.nope + m.rope + m.v) * selected
            sparse = k.work(flops, k.latent * (selected / p.gather_reuse + t), hw.bf16_tflops)
            timing["attention_s"] += layers * max(k.floor, proj + norm + sparse + idx + k.tp_comm(t))
        dense = k.work(2 * t * k.ffn, k.ffn * hw.main_weight_bytes + 4 * t * m.d, hw.main_tflops)
        timing["dense_s"] += m.dense_layers * max(k.floor, dense)
        moe = k.moe(batch * chunk, 1, m.experts, m.topk, m.shared, hw.main_tflops, hw.main_weight_bytes, routed_cost=routed_cost)
        timing["moe_s"] += moe_layers * max(k.floor, moe)
    timing["head_s"] = max(
        k.floor,
        k.work(
            2 * math.ceil(batch / a.ranks) * k.head,
            2 * k.head + 2 * math.ceil(batch / a.ranks) * m.d,
            hw.bf16_tflops,
        ),
    )
    latency = sum(timing.values())
    mem = k.memory(batch, length, False)
    peak = p.workspace_gb_rank + mem["memory_gb_rank"]
    cards = a.ranks // hw.ranks_per_card
    rate = batch * length / latency
    return {
        "p_pool_cards": cards,
        "input_tps_per_card": rate / cards,
        "input_tps_pool": rate,
        "p_requests_s": batch / latency,
        "prompt_batch_seconds": latency,
        "p_peak_gb_rank": peak,
        "p_fits": peak <= hw.memory_gb * a.memory_budget,
        "kv_gb_request": mem["kv_gb_rank"] / group_requests,
        "p_timing_groups": math.ceil(length / p.chunk_tokens) * 2 * (m.layers + m.repeat_moe_layers) + 1,
        **timing,
    }


def pd_rows(name, m, hw, a, dr, length, out, utilization, prefill, winner):
    raw = prefill_pool(m, hw, a, dr, length, prefill)
    cards = raw["p_pool_cards"]  # Dedicated P and D pools have the same physical size.
    daily_rent = hw.monthly_8_card_cny / (30 * 8) if hw.monthly_8_card_cny is not None else None

    def cost(tps):
        return daily_rent * 1e6 / (tps * 86400 * utilization) if daily_rent is not None else None

    p_row = {
        "hardware": name,
        **raw,
        "input_cost_cny_per_m": cost(raw["input_tps_per_card"]) if raw["p_fits"] else None,
    }
    cap_p = raw["p_requests_s"] if raw["p_fits"] else None
    cap_kv = prefill.kv_link_gb_s / raw["kv_gb_request"] if out > 1 else None
    decode_tps = winner["end_card_tps"] if winner is not None else None
    cap_d = cards * decode_tps / (out - 1) if out > 1 and decode_tps is not None else None
    row = {
        "hardware": name,
        "d_slo_ms": prefill.slo_ms,
        "p_cards": cards,
        "d_cards": cards,
        "p_requests_s": cap_p,
        "kv_requests_s": cap_kv,
        "d_requests_s": cap_d,
        "d_end_tps_card": decode_tps,
        "status": "pass",
        "bottleneck": None,
        "requests_s": None,
        "output_tps_all_cards": None,
        "cost_cny_per_m_output": None,
    }
    if cap_p is None:
        row["status"] = "prefill_out_of_memory"
    elif cap_d is None and out > 1:
        row["status"] = "no_decode_slo_point"
    else:
        limits = {"P": cap_p}
        if out > 1:
            limits.update(KV=cap_kv, D=cap_d)
        bottleneck = min(limits, key=limits.get)
        qps = limits[bottleneck]
        per_card = qps * out / (2 * cards)
        row.update(
            bottleneck=bottleneck,
            requests_s=qps,
            output_tps_all_cards=per_card,
            cost_cny_per_m_output=cost(per_card),
        )
    return p_row, row
