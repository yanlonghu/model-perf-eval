"""Storage and unfused routed-expert traffic for user-selected MoE formats."""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class RoutedFormat:
    weight_bits: int
    activation_bits: int
    scaling: str

    def expert_bytes(self, hidden, intermediate):
        """Two [I,D] matrices and one [D,I], with independent scale grids."""
        weights = 3 * hidden * intermediate * self.weight_bits // 8
        if self.scaling == "channel":
            return weights + 4 * (2 * intermediate + hidden)
        if self.scaling == "tile":
            return weights + 12 * ceil(hidden / 128) * ceil(intermediate / 128)
        return weights + 2 * intermediate * ceil(hidden / 32) + hidden * ceil(intermediate / 32)

    def input_bytes(self, width):
        payload = ceil(width * self.activation_bits / 8)
        if self.scaling == "channel":
            return payload + 4  # One dynamic FP32 activation scale per token.
        if self.scaling == "tile":
            return payload + 4 * ceil(width / 128)
        return payload + ceil(width / 32)  # E8M0 scale per 32 elements.

    def activation_io(self, hidden, intermediate):
        # Read packed input, write BF16 output. Gate/up and requantized SwiGLU
        # intermediates are each written and read once between the two GEMMs.
        return self.input_bytes(hidden) + 2 * hidden + 2 * (4 * intermediate + self.input_bytes(intermediate))

    def compute_peak(self, hardware, hw):
        if self.scaling == "mx" and self.activation_bits == 4:
            # FP4 dense ceiling proxy. 950DT ratio follows the published dense
            # FP4×FP4 vs FP8×FP4 ratio; retain the estimator's 8-bit baseline.
            return {"GB200": 10000, "GB300": 15000, "950DT": 2 * hw.index_tflops}[hardware]
        # INT4 W4A4 uses the INT8 ceiling pending device/shape measurements.
        return hw.index_tflops


FORMATS = {
    "int8_w8a8": RoutedFormat(8, 8, "channel"),
    "int4_w4a8": RoutedFormat(4, 8, "channel"),
    "int4_w4a4": RoutedFormat(4, 4, "channel"),
    "fp8": RoutedFormat(8, 8, "tile"),
    "mxfp8": RoutedFormat(8, 8, "mx"),
    "mxfp4": RoutedFormat(4, 8, "mx"),
    "mxfp4_w4a4": RoutedFormat(4, 4, "mx"),
}


@dataclass(frozen=True)
class ExpertCost:
    weight_bytes: int
    activation_io: int
    dispatch_bytes: int
    peak_tflops: float


def expert_cost(name, hardware, hw, hidden, intermediate):
    fmt = FORMATS[name]
    return ExpertCost(fmt.expert_bytes(hidden, intermediate), fmt.activation_io(hidden, intermediate),
                      fmt.input_bytes(hidden), fmt.compute_peak(hardware, hw))
