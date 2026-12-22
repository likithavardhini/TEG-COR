"""Load-scaling profiles: multiplier applied to nominal case33bw demand at time t."""
from typing import Callable

PEAK_FACTOR = 1.25


def make_profile(name: str, scale: float = 1.0) -> Callable[[float], float]:
    if name == "normal":
        return lambda t: scale
    if name == "peak":
        return lambda t: scale * PEAK_FACTOR
    raise ValueError(f"Load profile {name!r} is not implemented in Sprint 1 (normal, peak)")
