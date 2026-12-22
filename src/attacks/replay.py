"""Replay attack: retransmit frames recorded earlier in place of live ones (spec Section 5).

A man-in-the-middle suppresses the target devices' live frames during [start, end) and sends
the frames it recorded `record_offset_s` earlier, byte for byte: same values, sequence numbers,
device timestamps and therefore the same payload hashes.
"""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ReplaySpec:
    start: float
    end: float
    devices: frozenset
    offset: float

    def applies(self, device: str, t: float) -> bool:
        return self.start <= t < self.end and device in self.devices


def replay_spec(action: dict) -> ReplaySpec:
    start, dur, off = float(action["start"]), float(action["duration"]), float(action["record_offset_s"])
    if off < dur:
        raise ValueError("record_offset_s must be >= duration (frames must be recorded before they are replayed)")
    if start - off < 0:
        raise ValueError("replayed frames would come from before the run started")
    if not action.get("targets"):
        raise ValueError("REPLAY needs a non-empty targets list")
    return ReplaySpec(start, start + dur, frozenset(action["targets"]), off)


def apply_replay_values(observed: pd.DataFrame, devices: pd.Series, spec: ReplaySpec) -> pd.DataFrame:
    """Replace the target devices' values in the window by the values recorded `offset` seconds earlier."""
    out = observed.copy()
    key = ["device", "measurement", "asset_id"]
    tagged = out.assign(device=devices.values)
    target = tagged.device.isin(spec.devices) & (tagged.time >= spec.start) & (tagged.time < spec.end)
    src = tagged[tagged.device.isin(spec.devices)][key + ["time", "value"]]
    src = src.assign(time=src.time + spec.offset).rename(columns={"value": "replayed"})
    merged = tagged[target].reset_index().merge(src, on=key + ["time"], how="left").set_index("index")
    out.loc[merged.index, "value"] = merged.replayed.to_numpy()
    return out
