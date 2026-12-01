"""Critical-path prediction for one balanced model replica on physical ranks.

Decode latency is amortized per committed token. Prefill latency is the cold
synchronized batch service time through the first-token head. Global card
denominators and replica assignment are handled by optimizer.py.
"""

import math
from dataclasses import replace
from functools import lru_cache

from . import theory
from .topology import SUPERNODE_DEVICES
from .glm_kernel import HARDWARE as GLM_HARDWARE
from .glm_kernel import Assumptions, Draft, Kernel, Model, hot_rank_routes as _busy_routes
from .glm_pd import Prefill, prefill_pool
from .model_registry import MODELS, PROFILES, validate_model_options

# GB200 uses a separate memory and compute profile.
HARDWARE = dict(GLM_HARDWARE)
HARDWARE["GB200"] = replace(
    HARDWARE["GB300"],
    memory_gb=186,
    main_tflops=5000,
    index_tflops=5000,
    draft_tflops=5000,
    main_weight_bytes=1 + 4 / 16384,
    precision="FP8",
    rdma_gb_s=50,
)
DEEPSEEK = "deepseek-v4.1-flash"
STRATEGIES = {"none", "mtp", "dspark", "dflash"}
PREFILL_CHUNK = 1024


def compatible_layout(model, hardware, ep_ranks, tp, mode="none"):
    if model not in MODELS or hardware not in HARDWARE or min(ep_ranks, tp) < 1:
        return False
    hw = HARDWARE[hardware]
    profile = PROFILES[model]
    if mode not in profile["speculations"]:
        return False
    experts = profile["experts"]
    # The DSpark proxy networks for DeepSeek and GLM contain 128 routed experts.
    draft_fits = mode != "dspark" or model not in (DEEPSEEK, "glm-5.4") or 128 % ep_ranks == 0
    return (
        experts % ep_ranks == 0
        and draft_fits
        and ep_ranks % hw.ranks_per_card == 0
        and ep_ranks % tp == 0
        and tp in (1, 2, 4, 8)
        and tp <= hw.domain_ranks
    )


def expected_output(steps, acceptance):
    if steps == 0 or acceptance == 0:
        return 1.0
    if acceptance == 1:
        return float(steps + 1)
    return 1 + acceptance * (-math.expm1(steps * math.log(acceptance))) / (1 - acceptance)


@lru_cache(maxsize=16)
def _ds_hw(name):
    if name in theory.HARDWARE:
        return theory.HARDWARE[name]
    h = HARDWARE[name]
    # The checkpoint is mixed FP8/FP4. Use an 8-bit matrix
    # throughput proxy, including for GB300, instead of its MXFP4-only peak.
    return theory.Hardware(
        h.index_tflops,
        h.bf16_tflops,
        h.hbm_tb_s * 1000,
        h.link_gb_s,
        h.rdma_gb_s,
        h.domain_ranks,
        h.floor_us,
        h.memory_gb,
        h.link_gb_s,
        False,
        ep64_phase_floor_us=h.ep64_phase_floor_us,
        ep_module_floor_us=0 if name in SUPERNODE_DEVICES else None,
    )


def _deepseek_stage(
    hw, ep, tp, batch, context, q, draft, engram, *, groups=None, head=None, prefill=False, emitted=1
):
    dp = ep // tp
    source = math.ceil(batch / ep)
    group = math.ceil(batch / dp)
    # During cold prefill, request-local activations may be distributed across
    # TP members for non-attention operators, even at batch=1.
    if prefill:
        source = math.ceil(group * q / tp) / q
    n_experts, k = (128, 3) if draft else (384, 6)
    loads = None
    if prefill:
        # Long chunks enable balanced expert work over the pool even when only
        # one attention lane owns input requests.
        hits = max(k, batch * q * k / ep)
        residents = n_experts / ep
        loads = (residents * (1 - (1 - 1 / residents) ** hits), hits)
    elif batch < ep:
        loads = _busy_routes(batch * q, n_experts, k, ep)
    return theory._stage(
        theory.Ledger(hw, False),
        source,
        ep,
        tp,
        context,
        q,
        draft,
        engram,
        attention_requests=group,
        expert_load=loads,
        layer_groups=groups,
        head_positions=head,
        index_read_queries=group * math.ceil(q / 64) if prefill else None,
        emitted_positions=emitted,
    )


def _ds_weights(ep, tp, engram):
    total = sum(theory._memory(ep, tp, engram).values())
    # mtp.* bytes from the same 48 safetensors headers as the original memory ledger.
    dspark = (7_219_445_760 / ep + 352_665_600 / tp + 360_763_272) / 1e9
    return total - dspark, dspark


def _ds_prefill(hw, ep, tp, batch, context, engram):
    # CED: L0–19 consume the whole cold prompt. L20–39 replay at most 128
    # suffix tokens. Group equal full chunks at their mean visible prefix.
    enc = [g for g in theory.GROUPS if g[0][0] < 20]
    dec = [g for g in theory.GROUPS if g[0][0] >= 20]
    full, tail = divmod(context, PREFILL_CHUNK)
    elapsed = 0.0
    if full:
        each = _deepseek_stage(
            hw,
            ep,
            tp,
            batch,
            (full * PREFILL_CHUNK + 1) / 2,
            PREFILL_CHUNK,
            False,
            engram,
            groups=enc,
            head=0,
            prefill=True,
        )
        elapsed += full * sum(each)
    if tail:
        elapsed += sum(
            _deepseek_stage(
                hw,
                ep,
                tp,
                batch,
                context - (tail - 1) / 2,
                tail,
                False,
                engram,
                groups=enc,
                head=0,
                prefill=True,
            )
        )
    replay = min(context, 128)
    elapsed += sum(
        _deepseek_stage(
            hw,
            ep,
            tp,
            batch,
            context - (replay - 1) / 2,
            replay,
            False,
            engram,
            groups=dec,
            head=math.ceil(batch / ep),
            prefill=True,
        )
    )
    return elapsed


def _alternative_drafter(mode, hardware, d, vocab, ep, tp, batch, context, k, tau):
    """MTP/DFLASH proxies with explicit weights, blocks, KV and launches.

    TP shares attention and FFN weights. The target's vocabulary head is
    reused. FP8 matrices, BF16 activations/KV, GQA ratio 1:8.
    """
    ledger = theory.Ledger(_ds_hw(hardware), False)
    local = math.ceil(batch / (ep // tp))

    def mat(positions, params):
        return ledger.op("草稿矩阵", 2 * positions * params, params + 4 * positions * d)

    def kv_attention(positions, width, streams):
        return ledger.op(
            "草稿注意力",
            4 * positions * d * width / tp,
            streams * 2 * (d // 8) * 2 * width / tp + 4 * positions * d / tp,
            True,
        )

    def communications(t):
        return ledger.transfer("草稿AG/RS", tp, t * d * 2 / tp, 2, True)

    qkv_o = (2 * d * d + 2 * d * (d // 8)) / tp
    ffn = 3 * d * (2 * d) / tp
    head = d * vocab
    if mode == "mtp":
        # One shared autoregressive draft block reused recursively K times.
        feature = 2 * d * d
        one = (
            mat(local, feature)
            + mat(local, qkv_o)
            + kv_attention(local, context + k, local)
            + mat(local, ffn)
            + communications(local)
            + ledger.op("共享词表头", 2 * local * head, 2 * head + 4 * local * vocab, True)
        )
        total_us = k * one
        weights = feature + qkv_o + ffn
        cache = local * 2 * (d // 8) * 2 * (context + k) / tp
        scratch = 4 * local * vocab
    else:
        # Five dense block-diffusion layers condition on five target features.
        # Context KV projections are appended once per newly accepted position.
        layers, features = 5, 5
        feature = features * d * d
        new = local * tau
        t = local * k
        kv_projection = 2 * d * (d // 8) / tp
        per_layer = (
            mat(new, kv_projection)
            + mat(t, qkv_o)
            + kv_attention(t, context + k, local)
            + mat(t, ffn)
            + communications(t)
        )
        total_us = (
            mat(new, feature)
            + layers * per_layer
            + ledger.op("共享词表头", 2 * t * head, 2 * head + 4 * t * vocab, True)
        )
        weights = feature + layers * (qkv_o + ffn + kv_projection)
        cache = layers * local * 2 * (d // 8) * 2 * (context + k) / tp
        scratch = 4 * local * k * vocab
    return total_us / 1000, weights / 1e9, cache / 1e9, scratch / 1e9


def model_point(request, ep_ranks, tp, replica_batch):
    model, hardware, stage = request["model"], request["hardware"], request["stage"]
    mode = request.get("speculation", "none") if stage == "decode" else "none"
    if mode in ("off", "ar"):
        mode = "none"
    if not compatible_layout(model, hardware, ep_ranks, tp, mode):
        raise ValueError("模型或设备不支持该 EP/TP 组合")
    if not isinstance(replica_batch, int) or replica_batch < 1:
        raise ValueError("副本 batch 必须为正整数")
    if stage not in ("prefill", "decode"):
        raise ValueError("stage 须为 prefill 或 decode")
    if mode not in STRATEGIES:
        raise ValueError("不支持的投机类型")
    k = request.get("draft_steps", 0) if mode != "none" else 0
    p = request.get("acceptance", 0) if k else 0
    if mode != "none" and (not isinstance(k, int) or k < 1 or not 0 <= p <= 1):
        raise ValueError("投机步数须为正整数，接受概率须在0至1之间")
    if "max_context" in PROFILES[model]:
        validate_model_options(dict(request, speculation=mode, draft_steps=k))
    tau = expected_output(k, p)
    q = k + 1
    ctx = request["context_tokens"]
    hw = HARDWARE[hardware]
    ep, batch = ep_ranks, replica_batch
    if model == "longcat-2.0":
        from .longcat import point

        return point(request, hw, ep, tp, batch, mode, k, tau)
    if model in ("kimi-k3", "kimi-k3.1-pro"):
        from .kimi import point

        return point(request, hw, ep, tp, batch, mode, k, tau)
    budget = request.get("memory_budget_fraction", 0.9) * hw.memory_gb
    local = math.ceil(batch / (ep // tp))
    draft_ms = draft_mem = scratch = 0.0
    if model == DEEPSEEK:
        eng = hardware == "910B" and tp > 1
        ds_hw = _ds_hw(hardware)
        weights, dspark_weights = _ds_weights(ep, tp, eng)
        length = ctx + k
        kv = local * (890 * length + 40 * min(length, 128) * 528) / 1e9
        if stage == "prefill":
            target = _ds_prefill(ds_hw, ep, tp, batch, ctx, eng)
            scratch = local * min(ctx, PREFILL_CHUNK) * theory.D * 4 * 2 / 1e9
        else:
            target = sum(_deepseek_stage(ds_hw, ep, tp, batch, ctx, q, False, eng))
        if mode == "dspark":
            draft_ms = sum(_deepseek_stage(ds_hw, ep, tp, batch, ctx, k, True, eng, emitted=tau))
            draft_mem = dspark_weights
            kv += local * 3 * min(length, 128 + k) * 528 / 1e9
            scratch = 4 * math.ceil(batch / ep) * k * theory.V / 1e9
        d, v = theory.D, theory.V
    else:
        m = Model()
        a = Assumptions(ranks=ep)
        dr = Draft(tokens=max(1, k), acceptance=p)
        kernel = Kernel(m, hw, a, dr, tp, route_load=_busy_routes)
        mem = kernel.memory(batch, ctx if mode == "dspark" else ctx + k, mode == "dspark")
        kv = mem["kv_gb_rank"]
        weights = mem["target_weights_gb"]
        draft_mem = mem["draft_weights_gb"]
        scratch = mem["draft_workspace_gb"]
        if stage == "prefill":
            scratch = 2.0
            # The longest-position KV demand and fixed workspace are known before
            # walking the prompt in chunks. An OOM layout cannot generate a curve point.
            needed = weights + kv + scratch
            if needed > budget:
                return {
                    "latency_ms": None,
                    "target_ms": None,
                    "draft_ms": 0.0,
                    "tokens_per_step": 1.0,
                    "verify_positions": None,
                    "target_weights_gb_rank": weights,
                    "draft_weights_gb_rank": 0.0,
                    "kv_gb_rank": kv,
                    "workspace_gb_rank": scratch,
                    "memory_gb_rank": needed,
                    "capacity_gb_rank": budget,
                    "method": "冷 Prefill，显存超过预算",
                }
            target = (
                1000
                * prefill_pool(m, hw, a, dr, ctx, Prefill(), batch=batch, tp=tp, route_load=_busy_routes)[
                    "prompt_batch_seconds"
                ]
            )
        else:
            target = sum(kernel.target(batch, ctx, q).values())
        if mode == "dspark":
            draft_ms = kernel.draft_cost(batch, emitted_positions=tau)
        d, v = m.d, m.vocab
    if mode in ("mtp", "dflash"):
        draft_ms, draft_mem, extra_kv, scratch = _alternative_drafter(
            mode, hardware, d, v, ep, tp, batch, ctx, k, tau
        )
        kv += extra_kv
    latency = (target + draft_ms) / tau
    memory = weights + draft_mem + kv + scratch
    method = {
        "none": "主模型独立执行",
        "dspark": "三层并行块草稿与顺序 Markov 头",
        "mtp": "代理：一个 MTP 草稿层递归执行，逐位置读取共享词表头",
        "dflash": "代理：五层 GQA 块扩散草稿，读取目标特征和全上下文 KV",
    }[mode]
    if stage == "prefill":
        method = (
            "冷 Prefill，前20层全长、后20层重放尾部128个token"
            if model == DEEPSEEK
            else "冷 Prefill，1024-token 分块和 106 次逻辑层执行"
        )
    return {
        "latency_ms": latency,
        "target_ms": target,
        "draft_ms": draft_ms,
        "tokens_per_step": tau,
        "verify_positions": q if stage == "decode" else None,
        "target_weights_gb_rank": weights,
        "draft_weights_gb_rank": draft_mem,
        "kv_gb_rank": kv,
        "workspace_gb_rank": scratch,
        "memory_gb_rank": memory,
        "capacity_gb_rank": budget,
        "method": method,
    }
