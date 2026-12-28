"""Physical-side scenario timeline: load changes, branch faults with protection, and switching.

Every action is expanded into exact-time records:
  * load changes  -> per-load demand multiplier at time t
  * faults        -> fault shunt active over [start, breaker opening)
  * switch events -> breaker state changes (time the breaker actually moves)
  * commands      -> what the OT network carries (SCADA commands, protection pickup/trip)
The grid state at a sampling instant t is then a hashable key, so power flow runs once per distinct state.
"""
from dataclasses import dataclass, field

import numpy as np

from src.topology.asset_mapping import DeviceMap, branch_to_pp, bus_to_pp

BREAKER_OPERATE_S = 0.05     # protection trip -> contacts open
COMMAND_ACTUATE_S = 0.10     # SCADA command -> breaker moves
PICKUP_DELAY_S = 0.02        # fault inception -> relay pickup


@dataclass(frozen=True)
class GridState:
    load_scale: tuple          # multiplier per net.load row
    line_closed: tuple         # bool per BRANCH-1..37
    shunts: tuple              # ((pp_bus, p_mw, q_mvar), ...)


@dataclass
class Timeline:
    base_profile: object
    n_loads: int
    load_bus: np.ndarray
    default_closed: tuple
    load_events: list = field(default_factory=list)
    faults: list = field(default_factory=list)
    switch_events: list = field(default_factory=list)   # (time, branch_id, closed)
    commands: list = field(default_factory=list)        # OT-level records

    def state_at(self, t: float) -> GridState:
        scale = np.full(self.n_loads, float(self.base_profile(t)))
        for ev in self.load_events:
            if t < ev["start"] or (ev.get("end") is not None and t >= ev["end"]):
                continue
            ramp = ev.get("ramp_seconds") or 0.0
            frac = 1.0 if ramp <= 0 else min(1.0, (t - ev["start"]) / ramp)
            sel = np.ones(self.n_loads, bool) if ev.get("buses") is None else np.isin(
                self.load_bus, [bus_to_pp(b) for b in ev["buses"]])
            scale[sel] *= 1.0 + ev["magnitude"] * frac
        closed = list(self.default_closed)
        for when, br, state in sorted(self.switch_events):
            if when <= t:
                closed[branch_to_pp(br)] = state
        shunts = tuple((bus_to_pp(f["bus"]), f["p_mw"], f["q_mvar"])
                       for f in self.faults if f["start"] <= t < f["end"])
        return GridState(tuple(np.round(scale, 9)), tuple(closed), shunts)


def downstream_buses(net, dmap: DeviceMap, branch_id: str, closed: tuple | None = None) -> list[str]:
    """Buses fed through branch_id on the radial feeder (the side away from BUS-1)."""
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(f"BUS-{i}" for i in range(1, len(net.bus) + 1))
    closed = closed or tuple(net.line.in_service)
    for br, (a, b) in dmap.branch_buses.items():
        if closed[branch_to_pp(br)] and br != branch_id:
            g.add_edge(a, b)
    return sorted(set(g.nodes) - nx.node_connected_component(g, "BUS-1"), key=lambda s: int(s[4:]))


def build_timeline(actions: list[dict], control_commands: list[dict] | None, net, dmap: DeviceMap,
                   base_profile) -> Timeline:
    tl = Timeline(base_profile, len(net.load), net.load.bus.to_numpy(), tuple(bool(x) for x in net.line.in_service))
    if len(tl.default_closed) != len(net.line):
        raise AssertionError("unexpected branch count")

    def command(t, kind, source, target, act, authorized=True, actuates=True, reported=True):
        if reported:         # an unreported relay action moves the breaker but sends nothing to the collector
            tl.commands.append({"time": float(t), "kind": kind, "source": source, "target": target,
                                "action": act, "authorized": bool(authorized)})
        if actuates and act in ("open", "close", "trip"):
            delay = BREAKER_OPERATE_S if kind == "protection" else COMMAND_ACTUATE_S
            tl.switch_events.append((float(t) + delay, target, act == "close"))

    for c in control_commands or []:     # direct command list (tests and ad-hoc scenarios)
        command(c["time"], "scada", c.get("source", dmap.controller), c["target"], c["action"],
                c.get("authorized", True), actuates=not c.get("fails", False))

    for a in actions:
        kind = a["type"]
        if kind == "LOAD_CHANGE":
            tl.load_events.append({"start": float(a["start"]), "end": a.get("end"), "magnitude": float(a["magnitude"]),
                                   "ramp_seconds": float(a.get("ramp_seconds", 0.0)), "buses": a.get("buses")})
        elif kind == "BRANCH_FAULT":
            br, t0 = a["branch"], float(a["time"])
            relay = dmap.branch_device[br]
            fault_bus = dmap.branch_buses[br][1]
            t_trip = t0 + float(a.get("protection_delay_s", 1.0))
            tl.faults.append({"start": t0, "end": t_trip + BREAKER_OPERATE_S, "bus": fault_bus,
                              "p_mw": float(a.get("fault_p_mw", 2.0)), "q_mvar": float(a.get("fault_q_mvar", 4.0))})
            command(t0 + PICKUP_DELAY_S, "protection", relay, br, "pickup", reported=a.get("report_pickup", True))
            command(t_trip, "protection", relay, br, "trip", reported=a.get("report_trip", True))
            if a.get("restore"):
                command(t_trip + float(a["restore"]["delay_s"]), "scada", dmap.controller, a["restore"]["tie"], "close")
        elif kind == "SWITCHING":
            for c in a["commands"]:
                command(c["time"], "scada", dmap.controller, c["target"], c["action"], True)
        elif kind == "CONTROL_INJECTION":
            if a.get("forge_relay"):     # a spoofed message from the branch's own relay: it passes authentication
                relay = dmap.branch_device[a["target_branch"]]
                if a.get("forge_pickup"):
                    command(a["time"] - 1.0, "protection", relay, a["target_branch"], "pickup")
                command(a["time"], "protection", relay, a["target_branch"], "trip")
            else:
                command(a["time"], "scada", a.get("source", "ROGUE-HOST"), a["target_branch"], a["action"],
                        authorized=False, actuates=not a.get("fails", False))
    return tl
