"""Decode cost model for the DeepSeek V4.1 Flash checkpoint, in SI units.

We report a critical
path duration separately from the FLOP/byte ledger to preserve overlap.
"""

from dataclasses import dataclass, replace
from math import floor, isfinite
from numbers import Real
from typing import Optional

from .topology import STANDARD_EP64_US, SUPERNODE_EP64_US, ep_phase_floor_us


@dataclass(frozen=True)
class Hardware:
    low_tflops: float
    bf16_tflops: float
    hbm_gbs: float
    intra_gbs: float
    rdma_gbs: float
    domain_size: int
    module_floor_us: float
    memory_gb: float
    tp_link_gbs: float
    tp_link_per_peer: bool
    compute_efficiency: float = 0.52
    hbm_efficiency: float = 0.52
    network_efficiency: float = 0.52
    compute_io_overlap: float = 0.7
    tp_startup_us: float = 15
    tp_large_efficiency: float = 0.60
    tp_threshold_bytes: int = 1_000_000
    ep64_phase_floor_us: float = 0.0
    ep_module_floor_us: Optional[float] = None  # None inherits the general module floor.


HARDWARE = {
    "910B": Hardware(640, 320, 1600, 196, 25, 8, 40, 64, 28, True, ep64_phase_floor_us=STANDARD_EP64_US),
    "GB200": Hardware(
        5000, 2500, 8000, 900, 50, 72, 30, 186, 900, False,
        ep64_phase_floor_us=SUPERNODE_EP64_US, ep_module_floor_us=0,
    ),
}
D, I, V = 5120, 2304, 129280
EXPERT_PARAMS = 3 * D * I
ATT_REPLICATED = D * 1280 + D * 512
ATT_SHARDED = 1280 * (64 * 512) + (64 * 512) * 1024 + 8 * 1024 * D
INDEXER_PARAMS = 1280 * 4096 + D * 32
CHECKPOINT_URL = (
    "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6"
)


def _number(value, name, *, integer=False, minimum=0, maximum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < minimum
        or (integer and not isinstance(value, int))
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"{name} 超出取值范围或类型错误")
    return value


def _hardware(config):
    name = config.get("hardware", "910B")
    if not isinstance(name, str) or name not in HARDWARE:
        raise ValueError("hardware 请选择 910B 或 GB200")
    base = HARDWARE[name]
    overrides = config.get("hardware_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("hardware_overrides 应为对象")
    for key, value in overrides.items():
        if key not in base.__dataclass_fields__ or key == "tp_link_per_peer":
            raise ValueError(f"未知或固定拓扑字段 {key}")
        if key in ("compute_io_overlap", "tp_startup_us", "module_floor_us", "ep64_phase_floor_us", "ep_module_floor_us"):
            _number(value, key, maximum=1 if key == "compute_io_overlap" else None)
        elif "efficiency" in key:
            _number(value, key, minimum=1e-15, maximum=1)
        else:
            _number(value, key, integer=key in ("domain_size", "tp_threshold_bytes"), minimum=1e-15)
    return name, replace(base, **overrides)


def _memory(ep, tp, sharded_engram):
    """Stored language weights and scales, decimal GB; one additional routed replica."""
    routed = 288_777_830_400
    return {
        k: v / 1e9
        for k, v in {
            "主路由专家(含额外副本)": routed / ep + routed / 384,
            "草稿路由专家": 7_219_445_760 / ep,
            "Engram嵌入表": 202_758_032_400 / ep,
            "Attention复制投影": 394_912_000,
            "Attention分片投影": 5_054_873_600 / tp,
            "其他权重及尺度": 5_110_391_880 - (2 * 157_440_000 * (1 - 1 / tp) if sharded_engram else 0),
        }.items()
    }


class Ledger:
    def __init__(self, hardware, record):
        self.hw = hardware
        self.record = record
        self.components = []
        self.communication = []
        self.layers = []
        self.phase = ""
        self.group = ""
        self.repeat = 1

    def op(self, name, flops, io, bf16=False, count=1, *, peak_tflops=None):
        h = self.hw
        peak = peak_tflops or (h.bf16_tflops if bf16 else h.low_tflops)
        c = flops / (peak * 1e6 * h.compute_efficiency)
        m = io / (h.hbm_gbs * 1e3 * h.hbm_efficiency)
        single_us = max(h.module_floor_us, c + m - h.compute_io_overlap * min(c, m))
        if self.record:
            self.components.append(
                {
                    "阶段": self.phase,
                    "层组": self.group,
                    "层数": self.repeat,
                    "模块": name,
                    "每层调用次数": count,
                    "每次FLOPs": flops,
                    "每次HBM字节": io,
                    "每次计算us": c,
                    "每次访存us": m,
                    "每次预测us": single_us,
                }
            )
        return count * single_us

    def transfer(self, name, participants, bytes_per_peer, launches, tp=False):
        h = self.hw
        if participants == 1:
            return 0.0
        payload = (participants - 1) * bytes_per_peer
        eff = h.network_efficiency
        if tp:
            links = participants - 1 if h.tp_link_per_peer else 1
            if h.tp_link_per_peer and bytes_per_peer > h.tp_threshold_bytes:
                eff = h.tp_large_efficiency
            local, remote = payload, 0
            local_bw = h.tp_link_gbs * links
            startup = h.tp_startup_us
        else:
            local = min(participants - 1, h.domain_size - 1) * bytes_per_peer
            remote = payload - local
            local_bw = h.intra_gbs
            startup = 30 if remote else 5
        transport = (local / local_bw + remote / h.rdma_gbs) / (eff * 1000)
        op_us = startup + transport
        phase_floor = 0.0
        if not tp:
            phase_floor = ep_phase_floor_us(participants, h.domain_size, h.ep64_phase_floor_us)
            base_floor = h.module_floor_us if h.ep_module_floor_us is None else h.ep_module_floor_us
            op_us = max(base_floor, phase_floor, op_us)
        if self.record:
            self.communication.append(
                {
                    "阶段": self.phase,
                    "层组": self.group,
                    "层数": self.repeat,
                    "通信": name,
                    "每层次数": launches,
                    "单peer字节": bytes_per_peer,
                    "域内字节": local,
                    "域外字节": remote,
                    "域内带宽GB/s": local_bw,
                    "效率": eff,
                    "每次启动us": startup,
                    "每次EP拓扑下限us": phase_floor,
                    "每次跨节点EP下限us": phase_floor,  # Alias for existing report consumers.
                    "每次传输us": transport,
                    "每次总us": op_us,
                }
            )
        return launches * op_us


# Compute identical layers once. Layer 20 reads the full index at compression
# ratio 1, whereas layers 2/8/14 use ratio 2; layer 1 and 14 include Engram.
GROUPS = [
    ([0], 0, "none", False),
    ([1], 0, "none", True),
    ([2, 8], 2, "full", False),
    ([14], 2, "full", True),
    ([3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19], 2, "none", False),
    ([20], 1, "full", False),
    ([24, 28, 32, 36], 1, "reindex", False),
    ([21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35, 37, 38, 39], 1, "none", False),
]


def _stage(
    ledger,
    requests,
    ep,
    tp,
    context,
    q,
    draft,
    eng_sharded,
    *,
    attention_requests=None,
    expert_load=None,
    layer_groups=None,
    head_positions=None,
    index_read_queries=None,
    emitted_positions=4,
    expert_execution=None,
    component_repeats=1,
):
    """One critical path. Optional loads support nonuniform batches and chunked Prefill."""

    ledger.phase = "DSpark" if draft else "Verify"
    t = requests * q
    vocab_tp = tp if expert_execution and expert_execution.quantization == "nvfp4" else 1
    group_requests = requests * tp if attention_requests is None else attention_requests
    group_tokens = group_requests * q
    head_tokens = t if head_positions is None else head_positions
    op = ledger.op
    groups = [([0, 1, 2], 0, "none", False)] if draft else GROUPS
    if layer_groups is not None:
        groups = layer_groups
    group_total = 0.0
    for layers, ratio, index, engram in groups:
        ledger.group = ",".join(map(str, layers))
        ledger.repeat = len(layers)
        hc_weights = 3_932_376
        elapsed = op("mHC（两次混合）", 4 * t * 24 * 4 * D, 4 * t * 4 * D * 2 + hc_weights, True)
        if engram:
            bytes_eng = 157_440_000 / (tp if eng_sharded else 1) + 81_920
            elapsed += op("Engram投影", 2 * t * 6144 * (5 * D), bytes_eng)
            if eng_sharded and tp > 1:
                elapsed += ledger.transfer("Engram输入AG", tp, t * (6144 + 6144 / 32), 1, True)
                elapsed += ledger.transfer("Engram输出AG", tp, t * 5 * D * 2, 1, True)
        wp = ATT_REPLICATED + ATT_SHARDED / tp
        att_io = 9_184_000 + 117_555_200 / tp
        elapsed += op("Attention Q/KV/O投影", 2 * group_tokens * wp, att_io + group_tokens * 528)
        if index == "full":
            branches = 2 if ratio > 1 else 1
            weight = 10_486_784 if ratio == 2 else 5_243_904
            elapsed += op(
                "Compressor",
                2 * group_tokens * branches * D * 512,
                weight + group_tokens / ratio * 356,
                True,
            )
        if index != "none":
            positions = context / ratio if index == "full" else min(context / ratio, 16384)
            weight = 5_707_008 if index == "full" else 5_575_680
            elapsed += op(
                "Indexer投影与打分",
                2 * group_tokens * (INDEXER_PARAMS + 32 * 128 * positions),
                weight
                + (group_requests if index_read_queries is None else index_read_queries) * positions * 68,
            )
        win = min(context, 128) + (q if draft else 0)
        sparse = min(512, context / ratio) if ratio else 0
        elapsed += op(
            "稀疏Attention核心",
            4 * group_tokens / tp * 64 * 512 * (win + sparse),
            group_tokens * (win * 528 + sparse * 288),
            True,
        )
        experts = 128 if draft else 384
        routes = 3 if draft else 6
        gate_io = (1_311_744 if draft else 3_935_232)
        elapsed += op("MoE门控", 2 * t * experts * D, gate_io, True)
        local_experts = experts / ep + (0 if draft else 1)
        hits = t * routes
        if expert_load is not None:
            touched, hits = expert_load
            local_experts = touched
        if expert_execution is not None:
            expert_us, shared_overlap = expert_execution.layer(
                ledger, ep, tp, t, group_tokens, experts, routes, local_experts, hits
            )
            elapsed += expert_us
            expert_execution.moe_us += expert_us * len(layers) * component_repeats
        else:
            shared = op(
                "共享专家（与dispatch重叠）",
                2 * t * EXPERT_PARAMS,
                35_424_000,
            )
            dispatch = ledger.transfer("EP Dispatch（与共享专家重叠）", ep, t * routes * D / ep, 1)
            elapsed += max(shared, dispatch)
            elapsed += op(
                "路由专家",
                2 * hits * EXPERT_PARAMS,
                local_experts * 18_800_640,
            )
            elapsed += ledger.transfer("EP Combine", ep, t * routes * D * 2 / ep, 1)
            shared_overlap = min(shared, dispatch)
        attention_payload = (group_tokens / tp if vocab_tp > 1 else t) * D * 2
        for name in ("Attention AG", "Attention RS"):
            elapsed += ledger.transfer(name, tp, attention_payload, 1, True)
        group_total += elapsed * len(layers)
        if ledger.record:
            ledger.layers.append(
                {
                    "阶段": ledger.phase,
                    "层号(0开始)": ledger.group,
                    "重复层数": len(layers),
                    "单层us": elapsed,
                    "层组合计ms": elapsed * len(layers) / 1000,
                    "共享专家与Dispatch重叠us": shared_overlap,
                }
            )
    ledger.group, ledger.repeat = "阶段输出", 1
    extra = (
        op("LM Head", 2 * head_tokens * (V // vocab_tp) * D, 1_323_827_200 // vocab_tp, True)
        if head_tokens
        else 0
    )
    if vocab_tp > 1 and head_tokens:
        extra += ledger.transfer("分片词表输出 AG", tp, head_tokens * V * 2 / tp, 1, True)
    if draft:
        extra += op(
            "主干到草稿投影",
            2 * requests * emitted_positions * 3 * D * D,
            78_720_000,
        )
        extra += op(
            "Markov输出头", 2 * requests * 256 * V, 66_191_360, True, q
        )
    return group_total / 1000, extra / 1000


def evaluate(config):
    """Return the roofline ledger, memory feasibility and strict TPOT scenario scan."""
    if config.get("model", "deepseek-v4.1-flash") != "deepseek-v4.1-flash":
        raise ValueError("当前逐层配方支持 deepseek-v4.1-flash")
    name, hw = _hardware(config)
    ep = _number(config.get("ep", 32), "ep", integer=True, minimum=1)
    tp = _number(config.get("attention_tp", 1), "attention_tp", integer=True, minimum=1)
    if 128 % ep or 384 % ep or ep % tp or tp not in (1, 2, 4):
        raise ValueError("EP须整除128和384，Attention TP取1、2、4且整除EP")
    if tp > hw.domain_size:
        raise ValueError("Attention TP 必须在一个本地域内；当前配方仅建模域内 TP")
    context = _number(
        config.get("context_tokens", 131072), "context_tokens", integer=True, minimum=1, maximum=1048576
    )
    r = _number(config.get("requests_per_card", 8), "requests_per_card", integer=True, minimum=1)
    sweep = _number(
        config.get("scan_max_requests", r), "scan_max_requests", integer=True, minimum=1, maximum=4096
    )
    verify_q = _number(config.get("verify_tokens", 6), "verify_tokens", integer=True, minimum=1)
    draft_q = _number(config.get("draft_tokens", 5), "draft_tokens", integer=True, minimum=1)
    tau = _number(
        config.get("accepted_tokens_per_step", 4),
        "accepted_tokens_per_step",
        minimum=1,
        maximum=min(verify_q, draft_q + 1),
    )
    if context != 131072 and "kv_bytes_per_request" not in config:
        raise ValueError("改变上下文时需给出该长度的实占/估算 kv_bytes_per_request")
    kv = _number(
        config.get("kv_bytes_per_request", 119560192), "kv_bytes_per_request", integer=True, minimum=1
    )
    budget = _number(
        config.get("memory_budget_fraction", 0.9), "memory_budget_fraction", minimum=1e-15, maximum=1
    )
    slos = config.get("slo_ms", [5, 10, 15, 20])
    if not isinstance(slos, list) or not slos:
        raise ValueError("slo_ms 应为正阈值数组")
    for threshold in slos:
        _number(threshold, "slo_ms", minimum=1e-15)
    eng_sharded = name == "910B" and tp > 1
    weight_parts = _memory(ep, tp, eng_sharded)
    weights = sum(weight_parts.values())
    max_r = max(0, floor((hw.memory_gb * budget - weights) * 1e9 / (kv * tp)))

    def run(n, record):
        ledger = Ledger(hw, record)
        verify, vhead = _stage(ledger, n, ep, tp, context, verify_q, False, eng_sharded)
        draft, dhead = _stage(ledger, n, ep, tp, context, draft_q, True, eng_sharded)
        step = verify + vhead + draft + dhead
        tpot = step / tau
        return {
            "requests_per_card": n,
            "global_batch": n * ep,
            "verify_layers_ms": verify,
            "verify_head_ms": vhead,
            "draft_layers_ms": draft,
            "draft_extra_ms": dhead,
            "step_ms": step,
            "tpot_ms": tpot,
            "user_tps": 1000 / tpot,
            "tokens_per_s_per_card": n * 1000 / tpot,
            "cluster_output_tps": n * ep * 1000 / tpot,
            "weights_gb": weights,
            "weights_and_kv_gb": weights + n * tp * kv / 1e9,
            "memory_feasible": n <= max_r,
        }, ledger

    selected, ledger = run(r, True)
    curve = [selected if n == r else run(n, False)[0] for n in range(1, sweep + 1)]
    by_slo = []
    for threshold in slos:
        feasible = [p for p in curve if p["memory_feasible"] and p["tpot_ms"] < threshold]
        best = max(feasible, key=lambda p: p["tokens_per_s_per_card"], default=None)
        by_slo.append(
            {
                "strict_tpot_lt_ms": threshold,
                "requests_per_card": best["requests_per_card"] if best else None,
                "tokens_per_s_per_card": best["tokens_per_s_per_card"] if best else None,
                "tpot_ms": best["tpot_ms"] if best else None,
            }
        )
    return {
        "title": config.get("title", f"{name} EP{ep} TP{tp} Decode"),
        "summary": {
            "evidence": "theoretical",
            "model": "deepseek-v4.1-flash",
            "hardware": name,
            "stage": "decode",
            "ep": ep,
            "attention_tp": tp,
            "context_tokens": context,
            "verify_tokens": verify_q,
            "draft_tokens": draft_q,
            "accepted_tokens_per_step": tau,
            "mean_fraction_draft_tokens_accepted": (tau - 1) / draft_q,
            "max_requests_per_card_memory": max_r,
            **selected,
        },
        "tables": {
            "按TPOT筛选": by_slo,
            "权重GB每卡": [{"类别": key, "GB": value} for key, value in weight_parts.items()],
            "逐层耗时": ledger.layers,
            "计算访存组件": ledger.components,
            "通信组件": ledger.communication,
            "并发扫描": curve,
            "有效硬件参数": [{"参数": key, "取值": value} for key, value in vars(hw).items()],
        },
        "notes": [
            "理论估算；时间单位us/ms，GB与GB/s均十进制。配置中EP=物理卡数，TP在EP内分组。",
            "每层关键路径取max(共享专家,dispatch)，两项的原始时间可在不同账本查到。",
            "容量预算只含静态语言权重与KV，其他临时内存由预算预留。超预算并发仅作不可部署的理论对照。",
            "SLO取扫描区间与容量预算内的最大理论单卡TPS，严格使用TPOT < 阈值。",
            "注意力核心与Q/KV/O投影分项。Indexer计打分及索引读取，缺少独立TopK排序实测；远程Engram查表未单列。",
            f"检查点权重（含尺度）：{CHECKPOINT_URL}",
        ],
    }
