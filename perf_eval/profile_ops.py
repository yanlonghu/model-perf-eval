"""Single-rank time coefficients shared by checkpoint-based predictors, in milliseconds."""

from .glm_kernel import Assumptions
from .topology import ep_phase_floor_us


class Ops:
    def __init__(self, hw):
        self.hw = hw
        self.assumptions = Assumptions()

    def op(self, flops, traffic_bytes, peak_tflops=None):
        """Raw roofline time. Apply group() once per separately launched timing group."""
        a = self.assumptions
        comp_ms = flops / ((peak_tflops or self.hw.main_tflops) * 1e9 * a.compute_efficiency)
        mem_ms = traffic_bytes / (self.hw.hbm_tb_s * 1e9 * a.hbm_efficiency)
        return comp_ms + mem_ms - a.overlap * min(comp_ms, mem_ms)

    def group(self, duration_ms):
        return max(self.hw.floor_us / 1000, duration_ms)

    def tp(self, tp, payload_bytes):
        """AG plus RS of one full group's activation. Excludes EP traffic."""
        if tp <= 1 or payload_bytes == 0:
            return 0.0
        a = self.assumptions
        # 910B uses 28 GB/s per HCCS peer. Other profiles give aggregate per-rank bandwidth.
        is_910b = self.hw.domain_ranks == 8 and self.hw.link_gb_s == 196 and self.hw.ranks_per_card == 1
        bandwidth = min(self.hw.link_gb_s, 28 * (tp - 1)) if is_910b else self.hw.link_gb_s
        efficiency = 0.60 if is_910b and payload_bytes / tp > 1_000_000 else a.link_efficiency
        transferred = payload_bytes * (tp - 1) / tp
        return 2 * (a.tp_start_us / 1000 + transferred / (bandwidth * 1e6 * efficiency))

    def ep(self, ep, token_bytes):
        """One all-to-all phase. Bytes are the busiest sender's pre-locality routed payload."""
        if ep <= 1 or token_bytes == 0:
            return 0.0
        hw, a = self.hw, self.assumptions
        within = (min(ep, hw.domain_ranks) - 1) / (ep - 1)
        payload = token_bytes * (ep - 1) / ep
        startup = a.local_ep_start_us if ep <= hw.domain_ranks else a.remote_ep_start_us
        baseline = startup / 1000 + payload / (1e6 * a.link_efficiency) * (
            within / hw.link_gb_s + (1 - within) / hw.rdma_gb_s
        )
        return max(baseline, ep_phase_floor_us(ep, hw.domain_ranks, hw.ep64_phase_floor_us) / 1000)
