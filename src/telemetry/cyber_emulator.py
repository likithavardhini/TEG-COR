"""OT communication emulator (spec Section 6.2, cyber layer).

Every measuring device sends one telemetry packet per sampling step carrying its observed values.
The emulator assigns per-device clock offsets, latency with jitter, packet loss, sequence numbers and
payload hashes; applies impairments (DoS or benign degradation) and replays; and carries SCADA commands
and protection messages. Only packets that arrive reach the collector.
"""
import hashlib

import numpy as np
import pandas as pd

from src.attacks.dos import Impairment
from src.attacks.replay import ReplaySpec
from src.topology.asset_mapping import DeviceMap

PACKET_COLUMNS = ["msg_type", "src", "dst", "seq", "sample_time", "device_timestamp",
                  "arrival_time", "payload_hash", "authenticated", "target", "action"]


def device_of_row(dmap: DeviceMap, bus_id, branch_id) -> str:
    return dmap.device_for_bus(bus_id) if isinstance(bus_id, str) else dmap.branch_device[branch_id]


def tag_devices(observed: pd.DataFrame, dmap: DeviceMap) -> pd.Series:
    return pd.Series([device_of_row(dmap, b, br) for b, br in zip(observed.bus_id, observed.branch_id)],
                     index=observed.index, name="device")


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def emulate(observed: pd.DataFrame, dmap: DeviceMap, comm: dict, rng: np.random.Generator,
            commands: list[dict] | None = None, impairments: list[Impairment] | None = None,
            replays: list[ReplaySpec] | None = None) -> pd.DataFrame:
    """Return the collector-side packet log (dropped packets are absent)."""
    impairments, replays = impairments or [], replays or []
    dev = tag_devices(observed, dmap)
    devices = sorted(dev.unique())
    offset = dict(zip(devices, rng.normal(0.0, comm["clock_uncertainty_ms"] / 1000.0, len(devices))))
    lat0, jit0, loss0 = comm["latency_ms"] / 1000.0, comm["jitter_ms"] / 1000.0, comm["packet_loss_rate"]

    def link(device: str, t: float) -> tuple[float, float, float]:
        keep, lat, jit = 1.0 - loss0, lat0, jit0
        for imp in impairments:
            if imp.applies(device, t):
                keep *= 1.0 - imp.loss_rate
                lat += imp.extra_latency_ms / 1000.0
                jit = np.hypot(jit, imp.extra_jitter_ms / 1000.0)
        return 1.0 - keep, lat, jit

    rows, recorded = [], {}
    seq = {d: 0 for d in devices}
    for (t, d), grp in observed.assign(device=dev).groupby(["time", "device"], sort=True):
        t = float(t)
        seq[d] += 1
        # Frame = header (source, sequence, device timestamp) + body; a replayed frame repeats all of it.
        body = "|".join(f"{m}={v:.9g}" for m, v in zip(grp.measurement, grp.value))
        header = (seq[d], t + offset[d])
        recorded[(d, t)] = (*header, _hash(f"{d}|{header[0]}|{header[1]:.6f}|{body}"))
        frame = recorded[(d, t)]
        for rp in replays:
            if rp.applies(d, t) and (d, t - rp.offset) in recorded:
                frame = recorded[(d, t - rp.offset)]
        loss, lat, jit = link(d, t)
        if rng.random() < loss:
            continue
        latency = max(lat + jit * rng.standard_normal(), 0.0005)
        rows.append(("telemetry", d, dmap.controller, frame[0], t, frame[1], t + latency, frame[2],
                     True, None, None))

    for c in commands or []:
        t = float(c["time"])
        if c["kind"] == "protection":
            msg, src, dst = "protection", c["source"], dmap.controller
            ied = src
        else:
            msg, src, dst = "command", c["source"], dmap.branch_device[c["target"]]
            ied = dst
        loss, lat, jit = link(ied, t)
        if rng.random() < loss:
            continue
        latency = max(lat + jit * rng.standard_normal(), 0.0005)
        rows.append((msg, src, dst, None, t, t, t + latency, _hash(f"{msg}|{src}|{c['target']}|{c['action']}|{t}"),
                     bool(c.get("authorized", True)), c["target"], c["action"]))
    return pd.DataFrame(rows, columns=PACKET_COLUMNS).sort_values(["arrival_time"]).reset_index(drop=True)


def received_telemetry(observed: pd.DataFrame, packets: pd.DataFrame, dmap: DeviceMap) -> pd.DataFrame:
    """Observed rows whose packet reached the collector, with the packet's arrival time."""
    tel = packets[packets.msg_type == "telemetry"][["src", "sample_time", "arrival_time"]]
    tagged = observed.assign(device=tag_devices(observed, dmap))
    out = tagged.merge(tel, left_on=["device", "time"], right_on=["src", "sample_time"], how="inner")
    return out.drop(columns=["src", "sample_time"])
