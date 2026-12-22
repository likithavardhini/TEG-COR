"""Denial of Service: drop and delay OT traffic to/from target devices (spec Section 5)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Impairment:
    """Per-device network impairment over [start, end). devices=None means every device."""
    start: float
    end: float
    devices: frozenset | None
    loss_rate: float
    extra_latency_ms: float = 0.0
    extra_jitter_ms: float = 0.0
    malicious: bool = False

    def applies(self, device: str, t: float) -> bool:
        return self.start <= t < self.end and (self.devices is None or device in self.devices)


def dos_impairment(action: dict) -> Impairment:
    if not action.get("targets"):
        raise ValueError("DOS needs a non-empty targets list")
    if not 0 < float(action["loss_rate"]) <= 1:
        raise ValueError("DOS loss_rate must be in (0, 1]")
    start = float(action["start"])
    return Impairment(start, start + float(action["duration"]), frozenset(action["targets"]),
                      float(action["loss_rate"]), float(action.get("extra_latency_ms", 150.0)),
                      float(action.get("extra_jitter_ms", 30.0)), malicious=True)


def degradation_impairment(action: dict) -> Impairment:
    """Benign network degradation: congestion, lossy radio links, etc."""
    start = float(action["start"])
    devs = action.get("devices")
    return Impairment(start, start + float(action["duration"]), frozenset(devs) if devs else None,
                      float(action.get("loss_rate", 0.0)), float(action.get("extra_latency_ms", 0.0)),
                      float(action.get("extra_jitter_ms", 0.0)))
