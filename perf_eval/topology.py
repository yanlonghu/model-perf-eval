"""Topology assumptions for expert-parallel collectives."""


def ep_phase_floor_us(ep_ranks, domain_ranks, ep64_phase_floor_us):
    """Minimum duration of one dispatch or combine in one EP replica, in µs."""
    if ep_ranks <= domain_ranks:
        return 0.0
    return ep64_phase_floor_us * ep_ranks / 64
