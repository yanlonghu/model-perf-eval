"""Approximate readings from DeepSeek's 2026-11-28 offline DeepInfer charts."""

from bisect import bisect_left
from math import isclose


REVISION = "700814822b63fd04b73146b7deb346380cd90351"
BASE_URL = f"https://github.com/deepseek-ai/DeepInfer/blob/{REVISION}"
REFERENCE_TAU = 3.25
_CONTEXT = 131072
_BATCHES = (8, 16, 32, 64, 128, 256)

# The two official axes obey throughput/card = requests per DP rank × speed/user
# with CP=1. Fit the plotted marker centres to both axes, to ~0.1 token/s/user.
# The GPU curve is explicitly labelled SM100; the two GB models share this proxy.
_SPEEDS = {
    "Ascend 950DT": (332.0, 295.2, 212.8, 131.1, 71.4, 38.8),
    "NVIDIA SM100": (352.3, 338.9, 327.3, 281.9, 186.5, 108.1),
}
_FAMILY = {"950DT": "Ascend 950DT", "GB200": "NVIDIA SM100", "GB300": "NVIDIA SM100"}

# (input-token budget per DP rank, measured ms/prefill step, uncached tokens/s/card).
# Coordinates rounded to 1 ms and 100 tokens/s; these steps are chunks of prompts.
_PREFILL_POINTS = {
    "Ascend 950DT": (
        (2048, 79, 25800), (4096, 149, 27500), (8192, 275, 29800),
        (16384, 524, 31200), (32768, 1031, 31800),
    ),
    "NVIDIA SM100": (
        (4096, 59, 69100), (8192, 104, 79400), (16384, 191, 86100),
        (32768, 372, 88000), (65536, 744, 88000),
    ),
}


def _figure(family, stage):
    suffix = "_ascend" if family == "Ascend 950DT" else ""
    return f"{BASE_URL}/doc/images/{stage}_pareto{suffix}.png"


def reference_data(hardware):
    """Return human-readable source metadata and numeric plot data, or None."""
    family = _FAMILY.get(hardware)
    if family is None:
        return None
    decode_points = []
    for batch, speed in zip(_BATCHES, _SPEEDS[family]):
        latency = 1000 / speed
        decode_points.append({
            "batch_per_card": batch,
            "user_tokens_per_s": speed,
            "tokens_per_s_per_card": batch * speed,
            "latency_ms": latency,
            "step_ms": REFERENCE_TAU * latency,
        })
    prefill_cards = 8 if family == "Ascend 950DT" else 4
    return {
        "hardware_label": family,
        "hardware_proxy": family == "NVIDIA SM100",
        "model": "DeepSeek V4.1 Flash",
        "revision": REVISION,
        "release_date": "2026-11-28",
        "benchmark_scope": "offline",
        "readout": "digitized_figure",
        "release_source": f"{BASE_URL}/README.md#performance-benchmarks",
        "precision_source": f"{BASE_URL}/doc/inference_deployment_qa.md#low-precision-computation",
        "kernel_source": f"{BASE_URL}/deepinfer/model_executor/models/v4_modules/mlp.py#L183-L194",
        "method_source": f"{BASE_URL}/examples/sweep/plot_pareto.py#L58-L75",
        "decode": {
            "source": _figure(family, "decode"),
            "conditions": {
                "cards": 64, "ep": 64, "dp": 64, "tp": 1, "cp": 1, "scale_up_domains": 1,
                "context_tokens": _CONTEXT, "shared_prefix_tokens": 126976, "non_cached_tokens": 4096,
                "routed_experts": 384, "extra_experts": 64,
                "speculation": "dspark", "draft_steps": 3, "fixed_draft_length": True,
                "acceptance_mode": "per_position", "acceptance": 0.75,
                "tokens_per_step": REFERENCE_TAU,
                "routed_expert_precision": "FP8 activation × MXFP4 weight",
                "moe_kernel": "MegaMoE",
            },
            "points": decode_points,
        },
        "prefill": {
            "source": _figure(family, "prefill"),
            "conditions": {
                "cards": prefill_cards, "ep": prefill_cards, "dp": prefill_cards, "cp": 1,
                "scale_up_domains": 1, "context_tokens": _CONTEXT,
                "shared_prefix_tokens": 126976, "non_cached_tokens": 4096,
                "routed_experts": 384, "extra_experts": 32, "decoder_replay_tokens": 140,
            },
            "points": [
                {"token_budget_per_dp_rank": size, "step_ms": ms,
                 "noncached_input_tokens_per_s_per_card": throughput}
                for size, ms, throughput in _PREFILL_POINTS[family]
            ],
        },
    }


def decode_reference(hardware, ep, tp, replica_batch, context, steps, mode,
                     quantization, mega_kernel, tau):
    """Match a balanced, fixed-length DSpark Decode replica to the chart.

    Caller checks model, Decode stage, shared prefix and per-position acceptance
    convention. One measured physical step emits 3.25 tokens under this chart's
    normalization. An exact knot retains the digitized speed; interior points
    interpolate measured step duration in requests/rank. No extrapolation.
    """
    family = _FAMILY.get(hardware)
    if (family is None or ep != 64 or tp != 1 or context != _CONTEXT or
            steps != 3 or mode != "dspark" or quantization != "mxfp4" or
            mega_kernel not in (True, "on") or
            not isclose(tau, REFERENCE_TAU, rel_tol=0, abs_tol=1e-9)):
        return None
    batch, remainder = divmod(replica_batch, ep)
    if remainder or not _BATCHES[0] <= batch <= _BATCHES[-1]:
        return None

    speeds = _SPEEDS[family]
    right = bisect_left(_BATCHES, batch)
    at_knot = batch == _BATCHES[right]
    if at_knot:
        step_ms = 1000 * REFERENCE_TAU / speeds[right]
    else:
        left = right - 1
        fraction = (batch - _BATCHES[left]) / (_BATCHES[right] - _BATCHES[left])
        left_ms = 1000 * REFERENCE_TAU / speeds[left]
        right_ms = 1000 * REFERENCE_TAU / speeds[right]
        step_ms = left_ms + fraction * (right_ms - left_ms)
    latency = step_ms / tau
    speed = 1000 / latency
    kind = "sm100_proxy" if family == "NVIDIA SM100" else "official_chart"
    return {
        "latency_ms": latency,
        "step_ms": step_ms,
        "user_tokens_per_s": speed,
        "tokens_per_s_per_card": batch * speed,
        "evidence": kind + ("_point" if at_knot else "_interpolation"),
        "source": _figure(family, "decode"),
        "hardware_label": family,
    }
