"""Text-only Kimi K3 / K3.1 Pro single-replica critical path, milliseconds and decimal GB."""

import math
from functools import lru_cache
from types import SimpleNamespace

from .model_registry import PROFILES
from .profile_ops import Ops
from .routed_precision import expert_cost

PREFILL_CHUNK = 1024
ATTENTION_TILE = 64
PACKED_EXPERT_BYTES = 0.5 + 1 / 32


@lru_cache(maxsize=16)
def _geometry(model, tp):
    p = PROFILES[model]
    m = SimpleNamespace(**p["architecture"])
    d, h, v, k = m.hidden, m.heads, m.value_dim, m.kda_head_dim
    m.experts = p["experts"]
    m.tp = tp
    m.latent_entry = m.kv_rank + m.rope_dim
    m.index_entry = (m.index_head_dim + 4) if m.index_heads else 0
    # Q/K/V, full-rank output gate and output projection are all separate matrices.
    m.kda_planes = (5 * d * h * k + h * k * k + d * h) / tp + d * k
    m.mla_planes = (
        d * m.query_rank
        + d * m.latent_entry
        + h / tp * (m.query_rank * (m.nope_dim + m.rope_dim) + m.kv_rank * (m.nope_dim + v) + 2 * d * v)
    )
    m.index_planes = m.query_rank * m.index_heads * m.index_head_dim + d * (
        m.index_heads + m.index_head_dim
    )
    m.expert_params = 3 * m.expert_hidden * m.expert_width
    m.shared_params = 3 * d * m.shared_experts * m.expert_width / tp
    m.dense_params = 3 * d * m.dense_width / tp
    m.latent_projection = d * m.expert_hidden
    m.router_params = d * m.experts
    m.state = h / tp * k * k * 4
    m.conv_row = 3 * h / tp * k * 2
    m.head = d * m.vocab / tp
    m.residual_slots = math.ceil(m.layers / m.residual_block) + 1
    return m


def _mean_clipped(first, count, cap):
    """Mean visible keys over consecutive causal query positions, after selection."""
    if not cap:
        return first + (count - 1) / 2
    ramp = min(count, max(0, cap - first + 1))
    return (ramp * (first + (ramp - 1) / 2) + (count - ramp) * cap) / count


def _stage(m, ops, ep, batch, q, history, selected, prefill, hardware, routed_cost=None):
    """One verify or prefill block. history and selected are causal means per query."""
    from .prediction import _busy_routes

    hw, tp = ops.hw, m.tp
    local = math.ceil(batch / (ep // tp))
    tokens = local * q
    width = m.hidden
    peak = hw.bf16_tflops
    payload = 2 * width * tokens
    tp_ms = ops.tp(tp, payload)

    def matrix(params, rows=tokens):
        return ops.group(ops.op(2 * rows * params, 2 * params + 4 * rows * width, peak))

    # Three Q/K/V short convolutions and one read/write of each recurrent state per tile.
    # Verify stores intermediate candidate states so the engine can roll back a rejected suffix.
    tiles = math.ceil(q / ATTENTION_TILE) if prefill else 1
    state_images = 2 * tiles if prefill else 1 + q
    conv_active = m.conv_row * (m.kda_conv_kernel - 1)
    state_bytes = local * (m.state * state_images + 2 * tiles * conv_active)
    heads = m.heads / tp
    kda_math = tokens * heads * (8 * m.kda_head_dim**2 + 6 * m.kda_head_dim * m.kda_conv_kernel)
    kda = (
        matrix(m.kda_planes)
        + ops.group(ops.op(kda_math, state_bytes + 12 * tokens * heads * m.kda_head_dim, peak))
        + tp_ms
    )

    mla = matrix(m.mla_planes) + tp_ms
    # Cold prefill uses per-head QK/V dimensions; decode uses the absorbed MLA latent.
    attention_dims = (m.nope_dim + m.rope_dim + m.value_dim) if prefill else (m.latent_entry + m.kv_rank)
    tile_queries = q / tiles
    cache_rows = min(history, selected * tile_queries)
    mla_flops = 2 * tokens * heads * selected * attention_dims
    mla_traffic = (local * tiles * cache_rows + tokens) * m.latent_entry
    mla += ops.group(ops.op(mla_flops, mla_traffic, peak))
    if m.index_heads:
        # Index queries/keys and scoring are replicated within TP. Index TopK
        # scans the scalar scores for every visible key even at very long context.
        index_rows = tokens * history
        scan_flops = 2 * index_rows * m.index_heads * m.index_head_dim
        index_reads = (local * tiles * history + tokens) * m.index_entry
        score_bytes = 4 * index_rows
        mla += matrix(m.index_planes)
        mla += ops.group(ops.op(scan_flops, index_reads + score_bytes, hw.index_tflops))
        mla += ops.group(ops.op(2 * index_rows, score_bytes + 4 * tokens * selected, peak))

    # Six scalar-vector operations approximate normalization, score and residual
    # mixing per saved vector. Two residual mixers per layer access prior blocks.
    mean_blocks = 1 + sum(i // m.residual_block for i in range(m.layers)) / m.layers
    norms = ops.group(
        ops.op(tokens * width * (10 + 12 * mean_blocks), tokens * width * (8 + 4 * mean_blocks), peak)
    )
    embedding_gather = ops.group(ops.op(0, 2 * tokens * width))
    dense = matrix(m.dense_params) + tp_ms
    touched, assignments = _busy_routes(batch * q, m.experts, m.routed_topk, ep)
    expert_peak = hw.main_tflops if hardware in ("GB200", "GB300") else peak
    routed = ops.group(
        ops.op(
            2 * assignments * m.expert_params,
            touched * (routed_cost.weight_bytes if routed_cost else m.expert_params * PACKED_EXPERT_BYTES)
            + assignments * (routed_cost.activation_io if routed_cost else 4 * m.expert_hidden),
            routed_cost.peak_tflops if routed_cost else expert_peak,
        )
    )
    # A TP group's unique requests are distributed over its EP senders.
    # The busiest receiver may need more messages than the busiest sender.
    sender_routes = math.ceil(tokens / tp) * m.routed_topk
    transfer = ops.ep(ep, max(sender_routes, assignments) * 2 * m.expert_hidden)
    dispatch = (ops.ep(ep, max(sender_routes, assignments) * routed_cost.dispatch_bytes)
                if routed_cost else transfer)
    source_rows = math.ceil(tokens / tp)
    moe = (
        matrix(m.router_params, source_rows)
        + 2 * matrix(m.latent_projection, source_rows)
        + max(dispatch, matrix(m.shared_params) + tp_ms)
        + routed
        + transfer
    )
    return (
        embedding_gather
        + m.kda_layers * kda
        + m.mla_layers * mla
        + m.layers * norms
        + m.first_dense_layers * dense
        + (m.layers - m.first_dense_layers) * moe
    )


def _prompt(m, ops, ep, batch, length, hardware, routed_cost=None):
    # Group equal chunks on each side of the DSA top-k boundary. Evaluate the
    # causal mean in each group, preserving the exact total number of attended keys.
    full, tail = divmod(length, PREFILL_CHUNK)
    # The shipped DSA cap is a multiple of the prefill chunk length.
    groups = (
        (full,)
        if not m.index_topk
        else (min(full, m.index_topk // PREFILL_CHUNK), max(0, full - m.index_topk // PREFILL_CHUNK))
    )
    first, total = 1, 0.0
    for repeats in groups:
        if not repeats:
            continue
        n = repeats * PREFILL_CHUNK
        total += repeats * _stage(
            m,
            ops,
            ep,
            batch,
            PREFILL_CHUNK,
            first + (n - 1) / 2,
            _mean_clipped(first, n, m.index_topk),
            True,
            hardware, routed_cost,
        )
        first += n
    if tail:
        total += _stage(
            m,
            ops,
            ep,
            batch,
            tail,
            first + (tail - 1) / 2,
            _mean_clipped(first, tail, m.index_topk),
            True,
            hardware, routed_cost,
        )
    return total


def point(config, hw, ep, tp, batch, mode, steps, tau, quantization=None):
    """Return a per-rank memory budget and amortized per-user duration."""
    model = config["model"]
    p = PROFILES[model]
    m = _geometry(model, tp)
    context = config["context_tokens"]
    prefill = config["stage"] == "prefill"
    q = steps + 1
    if mode not in p["speculations"]:
        raise ValueError(f"{p['label']} 的预测配方未支持 {mode}")
    if context < 1 or context + steps > p["max_context"]:
        raise ValueError(f"{p['label']} 上下文及草稿最多 {p['max_context']:,} 个 token")
    if steps > p["max_draft_steps"].get(mode, 0):
        raise ValueError(f"{p['label']} 的 {mode} 草稿超出支持步数")
    ops = Ops(hw)
    local = math.ceil(batch / (ep // tp))
    c = p["checkpoint_bytes"]
    target_weights = (c["on_ep"] / ep + c["on_tp"] / tp + c["replicated"]) / 1e9
    routed_cost = None
    if quantization:
        routed_cost = expert_cost(quantization, config["hardware"], hw, m.expert_hidden, m.expert_width)
        # All 92 MoE layers own real routed experts, sharded across EP.
        slots = (m.layers - m.first_dense_layers) * m.experts / ep
        target_weights += slots * (routed_cost.weight_bytes - m.expert_params * PACKED_EXPERT_BYTES) / 1e9
    latent_cache = m.mla_layers * (m.latent_entry + m.index_entry) * (context + steps)
    recurrent_cache = m.kda_layers * (m.state + m.conv_row * (m.kda_conv_kernel - 1 + steps))
    kv = local * (latent_cache + recurrent_cache) / 1e9
    rows = local * (min(context, PREFILL_CHUNK) if prefill else q)
    # Fused/chunked DSA bounds the materialized logits tile; keep the maximum
    # layer-local workspace rather than multiplying it by the transformer depth.
    residuals = 2 * rows * m.hidden * m.residual_slots
    activation = rows * max(2 * m.dense_width / tp, 4 * m.heads * m.kda_head_dim / tp, 4 * m.hidden)
    scores = (
        (4 * min(rows, ATTENTION_TILE) * (context + steps) + 4 * rows * m.index_topk)
        if m.index_heads
        else 0
    )
    vocab = 4 * (local if prefill else rows) * m.vocab / tp
    # In verification the main model's intermediate recurrent states survive
    # to the acceptance decision; all KDA layers can need them simultaneously.
    rollback = local * steps * m.kda_layers * m.state
    scratch = (residuals + max(activation, scores, vocab) + rollback) / 1e9
    draft_ms = draft_weights = 0.0
    if mode != "none":
        from .kimi_draft import estimate

        draft_ms, draft_weights, draft_kv, draft_scratch = estimate(
            model, mode, hw, ep, tp, batch, context, steps, tau
        )
        kv += draft_kv
        scratch += draft_scratch
    memory = target_weights + draft_weights + kv + scratch
    budget = hw.memory_gb * config.get("memory_budget_fraction", 0.9)
    target = latency = None
    if memory <= budget:
        head_positions = local if prefill else rows
        head = ops.group(
            ops.op(
                2 * head_positions * m.head,
                2 * m.head + 4 * head_positions * m.vocab / tp,
                hw.bf16_tflops,
            )
        )
        if prefill:
            target = _prompt(m, ops, ep, batch, context, config["hardware"], routed_cost) + head
        else:
            target = (
                _stage(
                    m,
                    ops,
                    ep,
                    batch,
                    q,
                    context + (q - 1) / 2,
                    _mean_clipped(context, q, m.index_topk),
                    False,
                    config["hardware"], routed_cost,
                )
                + head
            )
        latency = (target + draft_ms) / tau
    attention = "DSA（Top-2048）" if m.index_heads else "全序列 MLA"
    method = f"69 层 KDA + 24 层{attention}，92 层潜空间 MoE，路由专家 {quantization or '检查点 MXFP4'}"
    if mode != "none":
        method += f"，{mode.upper()} 社区草稿"
    return {
        "latency_ms": latency,
        "target_ms": target,
        "draft_ms": draft_ms,
        "tokens_per_step": tau,
        "verify_positions": None if prefill else q,
        "target_weights_gb_rank": target_weights,
        "draft_weights_gb_rank": draft_weights,
        "kv_gb_rank": kv,
        "workspace_gb_rank": scratch,
        "memory_gb_rank": memory,
        "capacity_gb_rank": budget,
        "method": method,
    }
