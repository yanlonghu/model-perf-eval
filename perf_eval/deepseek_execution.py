"""Analytical MoE paths for the supported DeepSeek 1017 execution profiles.

Time is in microseconds. Matrix ceilings are dense, with the achieved
efficiencies from the hardware profile applied by Ledger.op. A fused call
is an ideal pipelined compute/communication bound, not a measured kernel.
"""
from dataclasses import dataclass
from typing import Optional

from .routed_precision import ExpertCost

from .theory import D, EXPERT_PARAMS, I

MXFP4_WEIGHT_BYTES = EXPERT_PARAMS // 2 + EXPERT_PARAMS // 32
SHARED_WEIGHT_BYTES = EXPERT_PARAMS + EXPERT_PARAMS // (32 * 32)
# Main routed projections in NVIDIA's safetensors. Each w1/w2/w3 has two
# replicated float32 scalars (weight_scale_2, input_scale) besides its blocks.
NVFP4_BLOCK_BYTES = EXPERT_PARAMS // 2 + EXPERT_PARAMS // 16
NVFP4_SCALAR_BYTES = 3 * 2 * 4
HOST_ENGRAM_BYTES = (384_006_168 + 384_016_682) * (128 + 8)
A8_BYTES = 1 + 1 / 32
A4_BYTES = 0.5 + 1 / 16


def _activation_io(positions, activation_bytes, intermediate=I):
    # Low-precision expert input, BF16 output. Between unfused GEMMs the
    # BF16 gate/up output and quantized SwiGLU result are written and read.
    boundary = D * (activation_bytes + 2)
    spills = 2 * (2 * intermediate * 2 + intermediate * activation_bytes)
    return positions * (boundary + spills)


@dataclass
class ExpertExecution:
    quantization: str
    mega: bool
    fp4_tflops: float
    moe_us: float = 0.0
    routed: Optional[ExpertCost] = None
    extra_slots: bool = True

    def layer(self, ledger, ep, tp, tokens, group_tokens, experts, routes, touched, hits):
        if self.quantization == "nvfp4":
            return self.tp_experts(ledger, tp, group_tokens, experts, routes), 0.0

        # Native DeepInfer: shared FP8, routed W4A8; both use the FP8 matrix
        # ceiling. FP4 weights alone do not make an NVFP4/W4A4 matrix.
        input_bytes = self.routed.dispatch_bytes if self.routed else D * A8_BYTES
        dispatch = ledger.transfer("EP Dispatch", ep, tokens * routes * input_bytes / ep, 1)
        combine = ledger.transfer("EP Combine", ep, tokens * routes * D * 2 / ep, 1)
        expert_weights = touched * (self.routed.weight_bytes if self.routed else MXFP4_WEIGHT_BYTES)
        if self.mega:
            # The routed and shared GEMMs compete for the same matrix units.
            # The fused device pipeline streams intermediate activations on
            # chip in this optimistic envelope. Both EP phases retain their
            # transport costs and topology floors on the network resource.
            compute = ledger.op(
                "MegaMoE（共享与路由专家）",
                2 * (tokens + hits) * EXPERT_PARAMS,
                expert_weights + SHARED_WEIGHT_BYTES + tokens * D * (A8_BYTES + 2),
            )
            return max(compute, dispatch + combine), None

        shared = ledger.op(
            "共享专家", 2 * tokens * EXPERT_PARAMS,
            SHARED_WEIGHT_BYTES + _activation_io(tokens, A8_BYTES),
        )
        routed = ledger.op(
            f"路由专家 {self.quantization}", 2 * hits * EXPERT_PARAMS,
            expert_weights + (hits * self.routed.activation_io if self.routed else _activation_io(hits, A8_BYTES)),
            peak_tflops=self.routed.peak_tflops if self.routed else None,
        )
        return max(shared, dispatch) + routed + combine, min(shared, dispatch)

    def tp_experts(self, ledger, tp, positions, experts, routes):
        # vLLM TP4 without expert parallelism. Every rank visits the same
        # logical experts and evaluates one intermediate-width shard of each.
        # Top-k selects distinct experts per token, uniform across tokens.
        touched = experts * (1 - (1 - routes / experts) ** positions)
        hits = positions * routes
        width = I / tp
        shared = ledger.op(
            "TP共享专家", 2 * positions * EXPERT_PARAMS / tp,
            SHARED_WEIGHT_BYTES / tp + _activation_io(positions, A8_BYTES, width),
        )
        routed = ledger.op(
            "TP路由专家 NVFP4", 2 * hits * EXPERT_PARAMS / tp,
            touched * (NVFP4_BLOCK_BYTES / tp + NVFP4_SCALAR_BYTES)
            + _activation_io(hits, A4_BYTES, width),
            peak_tflops=self.fp4_tflops,
        )
        # Two ring phases for the combined row-parallel expert outputs.
        reduce = ledger.transfer("MoE TP AllReduce", tp, positions * D * 2 / tp, 2, True)
        return shared + routed + reduce
