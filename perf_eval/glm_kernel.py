"""GLM MLA/IndexShare: per-rank critical path. Seconds, FLOPs and decimal bytes."""

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Optional

from .topology import STANDARD_EP64_US, SUPERNODE_EP64_US, ep_phase_floor_us


@dataclass(frozen=True)
class Model:
    d: int = 6144
    h: int = 64
    q: int = 2048
    kv: int = 512
    rope: int = 64
    nope: int = 192
    v: int = 256
    expert_width: int = 2048
    dense_width: int = 12288
    experts: int = 256
    topk: int = 8
    shared: int = 1
    layers: int = 78
    dense_layers: int = 3
    repeat_moe_layers: int = 28
    index_layers: int = 21
    index_heads: int = 32
    index_dim: int = 128
    index_topk: int = 2048
    vocab: int = 154880
    window: int = 128


@dataclass(frozen=True)
class Hardware:
    memory_gb: float
    hbm_tb_s: float
    bf16_tflops: float
    main_tflops: float
    index_tflops: float
    draft_tflops: float
    main_weight_bytes: float
    precision: str
    link_gb_s: float
    rdma_gb_s: float
    domain_ranks: int
    floor_us: float
    ranks_per_card: int
    monthly_8_card_cny: Optional[float] = None
    ep64_phase_floor_us: float = 0.0


W8 = 1 + 4 / 16384  # FP8/INT8 data plus one FP32 scale per 128×128 tile
HARDWARE = {
    "GB300": Hardware(
        279, 8, 2500, 15000, 5000, 5000, 0.5 + 1 / 32, "MXFP4", 900, 100, 72, 30, 1,
        ep64_phase_floor_us=SUPERNODE_EP64_US,
    ),
    "H200": Hardware(141, 4.8, 989.5, 1979, 1979, 1979, W8, "FP8", 450, 50, 8, 30, 1, ep64_phase_floor_us=STANDARD_EP64_US),
    "H20": Hardware(96, 4, 148, 296, 296, 296, W8, "FP8", 450, 50, 8, 30, 1, ep64_phase_floor_us=STANDARD_EP64_US),
    "950DT": Hardware(96, 4, 425, 850, 850, 850, W8, "FP8", 1008, 100, 1024, 30, 1, ep64_phase_floor_us=SUPERNODE_EP64_US),
    "910C": Hardware(64, 1.6, 280, 560, 560, 560, W8, "INT8", 196, 25, 64, 40, 2),
    "910B": Hardware(64, 1.6, 320, 640, 640, 640, W8, "INT8", 196, 25, 8, 40, 1, ep64_phase_floor_us=STANDARD_EP64_US),
}


@dataclass(frozen=True)
class Assumptions:
    ranks: int = 64
    compute_efficiency: float = 0.52
    hbm_efficiency: float = 0.52
    link_efficiency: float = 0.52
    overlap: float = 0.7
    memory_budget: float = 0.90
    tp_start_us: float = 15
    local_ep_start_us: float = 5
    remote_ep_start_us: float = 30


@dataclass(frozen=True)
class Draft:
    tokens: int = 3
    acceptance: float = 0.75
    layers: int = 3
    experts: int = 128
    topk: int = 3
    markov_dim: int = 256


@lru_cache(maxsize=4096)
def hot_rank_routes(positions, experts, topk, ranks):
    """Estimate the busiest rank using a Bernstein bound and expert occupancy."""
    resident = experts // ranks
    mean = positions * topk / ranks
    var = mean * (1 - 1 / ranks) * (experts - topk) / max(1, experts - 1)
    logn = math.log(ranks)
    hits = min(positions * min(topk, resident), mean + math.sqrt(2 * var * logn) + 2 * logn / 3)
    touched = min(
        hits, resident, max(min(topk, resident) / ranks, resident * (1 - (1 - 1 / resident) ** hits))
    )
    return touched, hits


class Kernel:
    def __init__(self, model, device, assumptions, draft, tp, route_load=hot_rank_routes, routed_cost=None):
        self.m, self.hw, self.a, self.draft, self.tp = model, device, assumptions, draft, tp
        self.route_load = route_load
        self.routed_cost = routed_cost
        m = model
        self.attn = (
            m.d * m.q
            + m.d * (m.kv + m.rope)
            + (m.q * m.h * (m.nope + m.rope) + m.kv * m.h * (m.nope + m.v) + m.h * m.v * m.d) / tp
        )
        self.expert = 3 * m.d * m.expert_width
        self.ffn = 3 * m.d * m.dense_width / tp
        self.index = m.q * m.index_heads * m.index_dim + m.d * m.index_dim
        self.index_bytes = self.index * W8 + 2 * m.d * m.index_heads
        self.latent = m.kv + 2 * m.rope
        self.head = m.d * m.vocab
        self.floor = device.floor_us * 1e-6

    def work(self, flops, traffic, peak):
        compute = flops / (peak * 1e12 * self.a.compute_efficiency)
        memory = traffic / (self.hw.hbm_tb_s * 1e12 * self.a.hbm_efficiency)
        return compute + memory - self.a.overlap * min(compute, memory)

    def tp_comm(self, positions):
        if self.tp == 1:
            return 0.0
        payload = (self.tp - 1) / self.tp * positions * self.m.d * 2
        transfer = payload / (self.hw.link_gb_s * 1e9 * self.a.link_efficiency)
        return 2 * (self.a.tp_start_us * 1e-6 + transfer)  # AG + RS

    def ep_comm(self, positions, topk, element_bytes):
        n, hw, a = self.a.ranks, self.hw, self.a
        if n == 1:
            return 0.0
        payload = positions * topk * (1 - 1 / n) * self.m.d * element_bytes
        local = (min(n, hw.domain_ranks) - 1) / (n - 1)
        startup = a.local_ep_start_us if n <= hw.domain_ranks else a.remote_ep_start_us
        baseline = startup * 1e-6 + payload / (1e9 * a.link_efficiency) * (
            local / hw.link_gb_s + (1 - local) / hw.rdma_gb_s
        )
        return max(baseline, ep_phase_floor_us(n, hw.domain_ranks, hw.ep64_phase_floor_us) * 1e-6)

    def moe(self, batch, q, experts, topk, shared, peak, weight_bytes, *, routed_cost=None):
        m, hw, n = self.m, self.hw, self.a.ranks
        t = math.ceil(batch / n) * q
        gate = m.d * experts
        router = self.work(2 * t * gate, 4 * gate + 4 * t * m.d, hw.bf16_tflops)
        shared_time = (
            self.work(
                2 * t * shared * self.expert, shared * self.expert * weight_bytes + 4 * t * m.d, peak
            )
            if shared
            else 0.0
        )
        resident, hits = experts / n, t * topk
        if batch < n:
            resident, hits = self.route_load(batch * q, experts, topk, n)
        weight_io = routed_cost.weight_bytes if routed_cost else self.expert * weight_bytes
        activation_io = routed_cost.activation_io if routed_cost else 4 * m.d
        routed = self.work(2 * hits * self.expert, resident * weight_io + hits * activation_io,
                           routed_cost.peak_tflops if routed_cost else peak)
        dispatch_bpe = routed_cost.dispatch_bytes / m.d if routed_cost else 1
        return router + max(shared_time, self.ep_comm(t, topk, dispatch_bpe)) + routed + self.ep_comm(t, topk, 2)

    def target(self, batch, context, q):
        m, hw, n = self.m, self.hw, self.a.ranks
        owner = math.ceil(batch / n) * q
        group = math.ceil(batch / (n // self.tp)) * q
        proj = self.work(
            2 * group * self.attn,
            self.attn * hw.main_weight_bytes + group * (4 * m.d + 2 * (m.kv + m.rope)),
            hw.main_tflops,
        )
        common = proj + self.tp_comm(group)
        norm = self.work(group * m.d * 12, group * m.d * 12, hw.bf16_tflops)
        repeated_norm = self.work(group * m.d * 20, group * m.d * 12, hw.bf16_tflops)
        index_flops = 2 * group * (self.index + m.index_heads * m.index_dim * context)
        index = self.work(
            index_flops, self.index_bytes + (group // q) * context * (m.index_dim + 4), hw.index_tflops
        )

        def sparse(selected):
            flops = 2 * group * (m.h / self.tp) * (2 * m.kv + m.rope) * selected
            return self.work(flops, group * selected * self.latent, hw.bf16_tflops)

        selected = min(m.index_topk, context)
        plain = common + norm + sparse(selected)
        repeat = common + repeated_norm + sparse(selected + min(m.window, context))
        floor = self.floor
        # Floor once per group, including the full indexer when present.
        attn = (
            (m.layers - m.index_layers) * max(floor, plain)
            + m.index_layers * max(floor, plain + index)
            + m.repeat_moe_layers * max(floor, repeat)
        )
        dense = self.work(
            2 * group * self.ffn, self.ffn * hw.main_weight_bytes + group * m.d * 4, hw.main_tflops
        )
        routed = self.moe(batch, q, m.experts, m.topk, m.shared, hw.main_tflops, hw.main_weight_bytes, routed_cost=self.routed_cost)
        head = self.work(2 * owner * self.head, 2 * self.head + owner * m.d * 2, hw.bf16_tflops)
        return {
            "attention_ms": 1e3 * attn,
            "dense_ms": 1e3 * m.dense_layers * max(floor, dense),
            "moe_ms": 1e3 * (m.layers - m.dense_layers + m.repeat_moe_layers) * max(floor, routed),
            "head_ms": 1e3 * max(floor, head),
        }

    def draft_cost(self, batch, emitted_positions=None):
        m, hw, dr, n = self.m, self.hw, self.draft, self.a.ranks
        k = dr.tokens
        tau = dr.tokens * dr.acceptance if emitted_positions is None else emitted_positions
        owner, busy = math.ceil(batch / n), math.ceil(batch / (n // self.tp))
        t, group = owner * k, busy * k
        proj_in, seed = 3 * m.d * m.d, m.d * (m.kv + m.rope)
        features = self.work(
            2 * owner * tau * proj_in, proj_in * W8 + owner * tau * 8 * m.d, hw.draft_tflops
        )
        att = self.work(
            2 * group * self.attn,
            self.attn * W8 + group * (4 * m.d + 2 * (m.kv + m.rope)),
            hw.draft_tflops,
        )
        att += self.work(2 * busy * tau * seed, seed * W8 + busy * tau * self.latent, hw.draft_tflops)
        width = m.window + k
        att += self.work(
            2 * group * (m.h / self.tp) * (2 * m.kv + m.rope) * width,
            group * width * self.latent,
            hw.bf16_tflops,
        )
        att += self.work(group * m.d * 12, group * m.d * 12, hw.bf16_tflops) + self.tp_comm(group)
        moe = self.moe(batch, k, dr.experts, dr.topk, 1, hw.draft_tflops, W8)
        logits = self.work(2 * t * self.head, 2 * self.head + 2 * t * m.vocab, hw.bf16_tflops)
        mark = self.work(
            2 * owner * m.vocab * dr.markov_dim,
            2 * m.vocab * dr.markov_dim + owner * m.vocab * 4,
            hw.bf16_tflops,
        )
        mark += self.work(
            2 * owner * (m.d + dr.markov_dim), (4 + 2 * owner) * (m.d + dr.markov_dim), hw.bf16_tflops
        )
        return 1e3 * (
            max(self.floor, features)
            + dr.layers * (max(self.floor, att) + max(self.floor, moe))
            + max(self.floor, logits)
            + k * max(self.floor, mark)
        )

    def memory(self, batch, context, speculative):
        m, hw, dr, n = self.m, self.hw, self.draft, self.a.ranks
        moe_layers = m.layers - m.dense_layers
        main = (
            m.layers * self.attn
            + m.dense_layers * self.ffn
            + moe_layers * (m.experts / n + m.shared) * self.expert
        ) * hw.main_weight_bytes
        if self.routed_cost:
            main += moe_layers * m.experts / n * (self.routed_cost.weight_bytes - self.expert * hw.main_weight_bytes)
        main += moe_layers * m.d * m.experts * 4 + m.index_layers * self.index_bytes + 4 * self.head
        length = context + (dr.tokens if speculative else 0)
        kv = (m.layers * length + m.repeat_moe_layers * min(m.window, length)) * self.latent
        kv += m.index_layers * length * (m.index_dim + 4)
        draft = workspace = 0.0
        if speculative:
            draft = 3 * m.d * m.d * W8 + dr.layers * (
                self.attn * W8 + 4 * m.d * dr.experts + (1 + dr.experts / n) * self.expert * W8
            )
            draft += 4 * m.vocab * dr.markov_dim + 4 * (m.d + dr.markov_dim)
            kv += dr.layers * (m.window + dr.tokens) * self.latent
            workspace = 4 * math.ceil(batch / n) * dr.tokens * m.vocab
        local = math.ceil(batch / (n // self.tp))
        return {
            "target_weights_gb": main / 1e9,
            "draft_weights_gb": draft / 1e9,
            "kv_gb_rank": local * kv / 1e9,
            "draft_workspace_gb": workspace / 1e9,
            "memory_gb_rank": (main + draft + local * kv + workspace) / 1e9,
        }

    def point(self, batch, context, speculative):
        dr = self.draft
        q = dr.tokens + 1 if speculative else 1
        tau = dr.tokens * dr.acceptance if speculative else 1.0
        target = self.target(batch, context, q)
        target_ms = sum(target.values())
        draft_ms = self.draft_cost(batch) if speculative else 0.0
        tpot = (target_ms + draft_ms) / tau
        cards = self.a.ranks // self.hw.ranks_per_card
        mem = self.memory(batch, context, speculative)
        return {
            "batch": batch,
            "tp": self.tp,
            "dp": self.a.ranks // self.tp,
            "context": context,
            "tpot_ms": tpot,
            "user_tps": 1000 / tpot,
            "pool_tps": 1000 * batch / tpot,
            "card_tps": 1000 * batch / (tpot * cards),
            "cards": cards,
            "target_ms": target_ms,
            "draft_ms": draft_ms,
            **target,
            **mem,
            "fits": mem["memory_gb_rank"] <= self.hw.memory_gb * self.a.memory_budget,
        }
