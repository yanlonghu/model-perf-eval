"""Regular major ticks shared by the interactive and exported SVG charts."""

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from math import ceil, frexp


def linear_ticks(low, high, *, intervals=5, speed_axis=False):
    """Enclose nonnegative values using round 1, 2 or 5 × 10ⁿ intervals."""
    lo, hi = Decimal(str(low)), Decimal(str(high))
    if speed_axis and hi > 0:
        # A flat or nearly flat series still needs a readable axis around its points.
        padding = max(Decimal(0), hi * Decimal(".05") - (hi - lo)) / 2
        lo, hi = max(Decimal(0), lo - padding), hi + padding
    if hi <= lo:
        hi = lo + 1
    preferred = (hi - lo) / intervals
    if speed_axis and high >= 10:
        preferred = max(Decimal(1), preferred)
    decade = Decimal(1).scaleb(preferred.adjusted())
    # Pick the closest nice step proportionally, retaining enough divisions to read a curve.
    step = min((decade * m for m in (1, 2, 5, 10)), key=lambda v: max(v / preferred, preferred / v))
    first = int((lo / step).to_integral_value(rounding=ROUND_FLOOR))
    last = int((hi / step).to_integral_value(rounding=ROUND_CEILING))
    return [float(step * i) for i in range(first, last + 1)]


def tick_label(value):
    """Format tick values at their actual precision, trimming numerical noise."""
    n = Decimal(str(value)).normalize()
    if n and (n.adjusted() <= -4 or n.adjusted() >= 7):
        mantissa, exponent = format(n, "E").split("E")
        return f"{mantissa}e{int(exponent)}"
    return format(n, ",f")


def batch_size_label(value):
    """Display a batch size without thousands separators or redundant decimal places."""
    return "bs-" + tick_label(value).replace(",", "")


def batch_ticks(low, high, plot_width):
    """Enclose positive request counts or fractional per-card loads on a log2 axis."""
    first_power = frexp(low)[1] - 1
    mantissa, exponent = frexp(high)
    last_power = max(exponent - (mantissa == 0.5), first_power + 1)
    longest_label = max(len(batch_size_label(2**k)) for k in range(first_power, last_power + 1))
    label_width = max(40, longest_label * 8 + 12)
    max_intervals = max(2, int(plot_width / label_width))
    stride = max(1, ceil((last_power - first_power) / max_intervals))
    first_power = first_power // stride * stride
    last_power = ceil(last_power / stride) * stride
    return [2**power for power in range(first_power, last_power + 1, stride)]
