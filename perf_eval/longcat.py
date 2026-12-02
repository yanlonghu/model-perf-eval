"""Checkpoint-based LongCat-2.0 sparse MLA, Shortcut MoE and native MTP model."""
import math

from .model_registry import PROFILES
from .profile_ops import Ops
from .routed_precision import expert_cost


def _sum_capped(length, cap):
    """Total count of causal keys available to queries 1 through length."""
    n = min(length, cap)
    return n * (n + 1) / 2 + (length - n) * n


class _LongCat:
    def __init__(self, hw, ep, tp, batch, routed_cost=None):
        self.routed_cost = routed_cost
        self.profile = PROFILES["longcat-2.0"]
        self.a = self.profile["architecture"]
        self.kind = "INT8" if hw.precision == "INT8" else "FP8"
        self.w = self.profile["weights"][self.kind]
        self.ops = Ops(hw)
        self.ep, self.tp, self.batch = ep, tp, batch
        self.local = math.ceil(batch / (ep // tp))
        self.d = self.a["hidden"]
        self.w8_peak = hw.index_tflops
        self.bf16_peak = hw.bf16_tflops
        self.mla_peak = self.bf16_peak if self.kind == "INT8" else self.w8_peak
        self.index_key_bytes = (2 * self.a["index_dim"] if self.kind == "INT8"
                                else self.a["index_dim"] + 4)

    def attention(self, positions, visible, selected, group, with_index):
        a, o, d, tp = self.a, self.ops, self.d, self.tp
        heads = a["heads"] / tp
        latent = a["kv_rank"] + a["rope_dim"]
        q_rank = a["q_rank"]
        rep = d * (q_rank + latent)
        by_head = heads * (q_rank * (a["nope_dim"] + a["rope_dim"])
                           + a["kv_rank"] * (a["nope_dim"] + a["value_dim"]))
        prolog = o.op(2 * positions * (rep + by_head),
                      group["qkv_replicated"] + group["qkv_sharded"] / tp
                      + 2 * positions * (d + q_rank + latent), self.mla_peak)
        if with_index:
            index_width = a["index_heads"] * a["index_dim"]
            index_params = q_rank * index_width + d * (a["index_dim"] + a["index_heads"])
            # Full index-key scan is a conservative fallback for unspecified HI recall ratios.
            index = o.op(2 * positions * index_params, group["index"], self.bf16_peak)
            score_peak = self.bf16_peak if self.kind == "INT8" else self.w8_peak
            index += o.op(2 * positions * visible * index_width,
                          positions * visible * (self.index_key_bytes + 8), score_peak)
            # Indexer and prolog can overlap. Charge the shared compute/HBM resource.
            prolog += index
        attended = o.op(2 * positions * heads * selected * (2 * a["kv_rank"] + a["rope_dim"]),
                        positions * (selected * 2 * latent + 2 * heads * a["kv_rank"]),
                        self.bf16_peak)
        out = o.op(2 * positions * heads * a["value_dim"] * d,
                   group["output_sharded"] / tp + 2 * positions * d, self.mla_peak)
        return o.group(prolog) + o.group(attended) + o.group(out) + o.tp(tp, positions * d * 2)

    def dense(self, positions, group):
        width = self.a["dense_width"] / self.tp
        flops = 6 * positions * self.d * width
        traffic = group["ffn_sharded"] / self.tp + positions * (2 * self.d + 6 * width)
        return (self.ops.group(self.ops.op(flops, traffic, self.w8_peak))
                + self.ops.tp(self.tp, 2 * positions * self.d))

    def routed(self, q):
        from .prediction import _busy_routes

        o, a, d = self.ops, self.a, self.d
        experts = self.profile["experts"]
        real = self.profile["assumed_real_experts_per_token"]
        gate = experts + a["identity_experts"]
        pos = self.local * q
        router = o.group(o.op(2 * pos * d * gate, self.w["router"] + pos * (2 * d + 4 * gate),
                              self.bf16_peak))
        touched, hits = _busy_routes(self.batch * q, experts, real, self.ep)
        width = a["expert_width"]
        cost = self.routed_cost
        weight_bytes = cost.weight_bytes if cost else self.w["real_expert"]
        activation_io = cost.activation_io if cost else 4 * d + 6 * width
        expert = o.group(o.op(6 * hits * d * width, touched * weight_bytes + hits * activation_io,
                              cost.peak_tflops if cost else self.w8_peak))
        # Each unique input is dispatched just once even when its attention was TP-sharded.
        sender_hits = math.ceil(self.batch / self.ep) * q * real
        network = o.ep(self.ep, max(sender_hits, hits) * 2 * d)
        dispatch = o.ep(self.ep, max(sender_hits, hits) * cost.dispatch_bytes) if cost else network
        return router + dispatch + network + expert

    def trunk(self, q, visible, selected):
        o, a, d = self.ops, self.a, self.d
        positions = self.local * q
        ngram_params = a["ngram_tables"] * a["ngram_width"] * d
        embed = o.group(o.op(2 * positions * ngram_params,
                             2 * ngram_params + 2 * positions * (a["ngram_tables"] + 3) * d,
                             self.bf16_peak)) + o.tp(self.tp, 2 * positions * d)
        group = self.w["main_groups"]
        att1 = self.attention(positions, visible, selected, group, True)
        att2 = self.attention(positions, visible, selected, group, False)
        two_dense = 2 * self.dense(positions, group)
        # Serialized resource charge. The two branches on shared cores can overlap on real deployments.
        block = att1 + self.routed(q) + att2 + two_dense
        return embed + a["blocks"] * block

    def head(self, positions):
        head_params = self.d * self.a["vocab"] / self.tp
        return self.ops.group(self.ops.op(2 * positions * head_params,
                                          2 * head_params + positions * (2 * self.d + 4 * self.a["vocab"] / self.tp),
                                          self.bf16_peak))

    def draft(self, context, steps):
        # There is one physical shared MTP layer in weight_map. It has its own
        # input embeddings, a hidden/embedding fusion projection, dense FFN, and shared LM head.
        pos, tp, d = self.local, self.tp, self.d
        group = self.w["mtp_groups"]
        fuse = self.ops.group(self.ops.op(4 * pos * d * d / tp,
                                           self.w["mtp_eh_proj"] / tp + 6 * pos * d, self.w8_peak))
        head = self.head(pos)
        dense = self.dense(pos, group)
        total = 0.0
        for depth in range(steps):
            visible = context + depth + 1
            attn = self.attention(pos, visible, min(visible, self.a["index_topk"]), group, depth == 0)
            total += fuse + attn + dense + head
        return total

    def memory(self, length, active_q, mode, prefill):
        w, a = self.w, self.a
        target = w["target_ep"] / self.ep + w["target_tp"] / self.tp + w["target_replicated"]
        if self.routed_cost:
            slots = a["blocks"] * self.profile["experts"] / self.ep
            target += slots * (self.routed_cost.weight_bytes - w["real_expert"])
        use_mtp = int(mode == "mtp")
        draft = use_mtp * (w["draft_tp"] / self.tp + w["draft_replicated"])
        stored_layers = a["blocks"] * a["sub_layers"] + use_mtp
        index_layers = a["blocks"] + use_mtp
        kv = self.local * length * (2 * stored_layers * (a["kv_rank"] + a["rope_dim"])
                                    + index_layers * self.index_key_bytes)
        # N-gram gather + projection temporary, sparse attention rows and sharded logits.
        per_token = max(2 * self.d * (a["ngram_tables"] + 1),
                        4 * a["index_topk"], 4 * a["vocab"] / self.tp if not prefill else 0)
        scratch = self.local * max(active_q * per_token, 4 * a["vocab"] / self.tp,
                                   4 * length * min(64, active_q))
        return [b / 1e9 for b in (target, draft, kv, scratch)]


def point(config, hw, ep, tp, batch, mode, steps, tau, quantization=None):
    shape = PROFILES["longcat-2.0"]["architecture"]
    cost = expert_cost(quantization, config["hardware"], hw, shape["hidden"], shape["expert_width"]) if quantization else None
    kernel = _LongCat(hw, ep, tp, batch, cost)
    ctx = config["context_tokens"]
    prefill = config["stage"] == "prefill"
    if mode not in kernel.profile["speculations"] or (mode == "mtp" and not 1 <= steps <= 3):
        raise ValueError("LongCat-2.0 支持普通解码和 1 至 3 步原生 MTP")
    # q positions in a verification pass include the uncommitted seed.
    q = min(1024, ctx) if prefill else steps + 1
    target_weights, draft_weights, kv, workspace = kernel.memory(ctx + steps, q, mode, prefill)
    memory = target_weights + draft_weights + kv + workspace
    budget = config.get("memory_budget_fraction", .9) * hw.memory_gb
    method = (f"LongCat-2.0 {kernel.kind} 检查点；38 个 Shortcut MoE 块，"
              "稀疏 MLA 上限 2048，索引跨两层共享。")
    if mode == "mtp":
        method += "原生 MTP 复用一个草稿层与一次索引。"
    if prefill:
        method += "冷 Prefill，每条序列按最多 1024 token 分块计时。"
    result = {
        "latency_ms": None, "target_ms": None, "draft_ms": 0.0, "tokens_per_step": tau,
        "verify_positions": None if prefill else q, "target_weights_gb_rank": target_weights,
        "draft_weights_gb_rank": draft_weights, "kv_gb_rank": kv, "workspace_gb_rank": workspace,
        "memory_gb_rank": memory, "capacity_gb_rank": budget, "method": method,
    }
    if memory > budget:
        return result
    topk = kernel.a["index_topk"]
    if prefill:
        # Equal-sized chunks share the mean causal scan depth. Group the remainder
        # separately so partially filled prompts pay their own startup/weight traffic.
        full, remainder = divmod(ctx, q)
        prefix = full * q
        target = full * kernel.trunk(q, (prefix + 1) / 2, _sum_capped(prefix, topk) / prefix)
        if remainder:
            selected = (_sum_capped(ctx, topk) - _sum_capped(prefix, topk)) / remainder
            target += kernel.trunk(remainder, (prefix + ctx + 1) / 2, selected)
        target += kernel.head(kernel.local)
        draft = 0.0
    else:
        # Visible length includes the seed token and the candidate prefix per verification query.
        selected = (_sum_capped(ctx + steps, topk) - _sum_capped(ctx - 1, topk)) / q
        target = kernel.trunk(q, ctx + steps / 2, selected) + kernel.head(kernel.local * q)
        draft = kernel.draft(ctx, steps) if mode == "mtp" else 0.0
    result.update(target_ms=target, draft_ms=draft, latency_ms=(target + draft) / tau)
    return result
