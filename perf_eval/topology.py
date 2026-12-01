"""Topology assumptions for expert-parallel collectives."""


# Per-phase simulation anchors in microseconds for one EP64 replica.
STANDARD_EP64_US = 100
SUPERNODE_EP64_US = STANDARD_EP64_US / 4
SUPERNODE_DEVICES = frozenset({"GB200", "GB300", "950DT"})


def ep_phase_floor_us(ep_ranks, domain_ranks, ep64_phase_floor_us):
    """Minimum duration of one dispatch or combine in one EP replica, in µs."""
    # A large EP group has a floor even when it fits inside a single scale-up fabric.
    if ep_ranks <= min(8, domain_ranks):
        return 0.0
    return ep64_phase_floor_us * ep_ranks / 64
