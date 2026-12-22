"""Raw detector outputs -> canonical, asset-mapped Event records."""
import math
import uuid

from src.graph.event_schema import SCHEMA_VERSION, Event
from src.topology.asset_mapping import DeviceMap

_NS = uuid.UUID("5f2b8c1e-7d4a-4e0b-9c33-1e2f3a4b5c6d")


def _clean(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def normalize(raw: list[dict], layer: str, module: str, dmap: DeviceMap,
              clock_uncertainty_s: float, run_tag: str) -> list[Event]:
    events = []
    for r in raw:
        bus = r.get("bus_id")
        asset = r.get("asset_id") or dmap.device_for_bus(bus)
        if bus is None:
            bus = dmap.bus_for_device(asset)
        key = f"{run_tag}|{layer}|{r['event_type']}|{asset}|{r.get('branch_id')}|{r['event_time']:.6f}"
        events.append(Event(
            event_id=str(uuid.uuid5(_NS, key)),
            event_time=float(r["event_time"]),
            arrival_time=max(float(r["arrival_time"]), float(r["event_time"])),
            layer=layer,
            event_type=r["event_type"],
            asset_id=asset,
            bus_id=bus,
            branch_id=r.get("branch_id"),
            observed_value=_clean(r.get("observed_value")),
            expected_value=_clean(r.get("expected_value")),
            anomaly_score=float(r["anomaly_score"]),
            confidence=float(r["confidence"]),
            clock_uncertainty=clock_uncertainty_s,
            provenance={"module": module, "schema_version": SCHEMA_VERSION, "rtu": dmap.rtu_for_device(asset),
                        **{k: v for k, v in r.get("detail", {}).items()}},
        ))
    return events
