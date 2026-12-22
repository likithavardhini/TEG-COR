"""Candidate incident windows (spec Section 11, step 4).

A window [t0 - W_pre, t0 + W_post] opens at the first alert t0 not covered by the previous window. An alert
at a location the open window has not seen, after at least `quiet_seconds` without any alert, is treated as a
separate episode: it closes that window early and opens its own. Otherwise one stray alert could absorb the
start of an unrelated attack and the attack would never get a verdict.
Legitimate command records are context, not alerts, so they never open a window. Nothing here sees labels.
"""
from dataclasses import dataclass, replace

from src.graph.event_schema import Event

NON_TRIGGERS = {"command_issued", "no_command_issued"}


@dataclass(frozen=True)
class Window:
    start: float
    trigger: float
    end: float
    triggered: bool = True


def candidate_windows(events: list[Event], cfg: dict, t_max: float) -> list[Window]:
    """Triggered windows in time order. Alerts too close to t_max for a full window are left out."""
    pre, post, quiet = cfg["pre_seconds"], cfg["post_seconds"], cfg.get("quiet_seconds", float("inf"))
    out, seen, last = [], set(), -float("inf")
    for e in sorted(events, key=lambda e: e.event_time):
        if e.event_type in NON_TRIGGERS or e.event_time + post > t_max:
            continue
        place = e.bus_id or e.asset_id
        is_open = bool(out) and e.event_time <= out[-1].end
        if is_open and e.event_time - last >= quiet and place not in seen:
            out[-1] = replace(out[-1], end=e.event_time - 1e-6)
            is_open = False
        if not is_open:
            out.append(Window(e.event_time - pre, e.event_time, e.event_time + post))
            seen = set()
        seen.add(place)
        last = e.event_time
    return out


def sampled_window(rng, cfg: dict, t_max: float) -> Window:
    """A window at a random time, for runs in which no alert fired."""
    t0 = float(rng.uniform(cfg["pre_seconds"], t_max - cfg["post_seconds"]))
    return Window(t0 - cfg["pre_seconds"], t0, t0 + cfg["post_seconds"], triggered=False)


def window_events(events: list[Event], w: Window) -> list[Event]:
    return [e for e in events if w.start <= e.event_time <= w.end]
