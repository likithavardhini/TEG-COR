"""Stealthy (residual-evading) false data injection, the attack of Liu, Ning and Reiter (2009) in AC form.

A naive FDI changes one reading, so the falsified value disagrees with the others and the state estimator's
residuals expose it. A stealthy attacker who knows the network model instead moves the *estimated state*
from its own estimate x_hat to a chosen x_fake and falsifies every reading that depends on it consistently:

    z_attacked = z + h(x_fake) - h(x_hat)

The control centre's estimator then converges to x_fake with the same residuals as without the attack, so
residual-based bad-data detection cannot see it. Two ways to choose x_fake:

- mode "local" (the textbook attack): shift only the target bus's voltage magnitude by `delta`. Few readings
  change (the target's V, P/Q at the target and its neighbours, adjacent line currents: 2-4 devices), but on
  a distribution feeder the implied P/Q readings are absurd: tens of times the normal load, or negative.
- mode "load" (a plausible attack): pretend the target bus's load changed by `load_multiplier` and solve the
  power flow for the state that would follow. Every reading then looks like a genuine load change, but the
  change reaches voltages and currents along the whole feeder path, so most field devices must be falsified.
  Readings that would move by less than `min_change_sigma` sensor standard deviations are left alone.

`only_voltage` gives the naive comparison: same shift and ramp, but only the target's |V| readings change.

Defence modelled here: *secured devices*, whose data are authenticated end to end (for example IEC 62351) so
the attacker cannot alter them. The attacker goes ahead and leaves their readings true. Where the plan needed
a large change on a secured device, the remaining falsified readings no longer agree and the residuals expose
them; where it needed only a change within sensor noise, the attack stays hidden. (A more capable attacker
could search for a different x_fake that avoids the secured devices; not modelled.)

The substation's feeder-head meter is outside this model on purpose: it is assumed trusted, and the attacker
never alters it (see the `substation_meter` option of the scenario and of the physical detector).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.detection.physical_detector import WLSEstimator
from src.topology.asset_mapping import SLACK_BUS, DeviceMap, bus_to_pp, pp_to_branch


@dataclass(frozen=True)
class StealthySpec:
    target_buses: tuple
    start: float
    duration: float
    mode: str = "local"             # "local" (shift |V|) or "load" (fake load change)
    delta: float = -0.03            # local: relative change of the targets' |V|
    load_multiplier: float = 2.0    # load: fake load at the targets = multiplier x their load
    ramp_seconds: float = 20.0      # slow ramp up and down: no voltage step for the step detector
    min_change_sigma: float = 0.1   # load mode: leave readings that move less than this alone
    secured_devices: frozenset = field(default_factory=frozenset)
    only_voltage: bool = False

    def factor(self, t: float) -> float:
        """Fraction of the full attack applied at time t: ramps up, holds, ramps down (0 outside)."""
        end = self.start + self.duration
        if not self.start <= t < end:
            return 0.0
        if self.ramp_seconds <= 0:
            return 1.0
        return float(min(1.0, (t - self.start) / self.ramp_seconds, (end - t) / self.ramp_seconds))


def stealthy_spec(action: dict) -> StealthySpec:
    targets = tuple(action.get("target_buses") or [action["target_bus"]])
    for b in targets:
        bus_to_pp(b)
        if b == SLACK_BUS:
            raise ValueError("Stealthy FDI cannot target the slack bus BUS-1")
    mode = action.get("mode", "local")
    if mode not in ("local", "load"):
        raise ValueError(f"Unknown stealthy FDI mode {mode!r}")
    if mode == "local" and not 0 < abs(float(action.get("delta", -0.03))) < 0.5:
        raise ValueError("delta must be a relative change between 0 and 0.5 in size")
    if mode == "load" and not float(action.get("load_multiplier", 2.0)) > 0:
        raise ValueError("load_multiplier must be positive")
    if action.get("only_voltage") and mode != "local":
        raise ValueError("only_voltage applies to mode 'local'")
    return StealthySpec(targets, float(action["start"]), float(action["duration"]), mode,
                        float(action.get("delta", -0.03)), float(action.get("load_multiplier", 2.0)),
                        float(action.get("ramp_seconds", 20.0)), float(action.get("min_change_sigma", 0.1)),
                        frozenset(action.get("secured_devices") or ()), bool(action.get("only_voltage", False)))


class ReadingModel:
    """The attacker's model of the readings: V at every bus, P/Q at load buses and the current of every radial
    line, as functions of the state (angles of non-slack buses, then all magnitudes), in engineering units."""

    def __init__(self, net, noise_cfg: dict, dmap: DeviceMap):
        self.est = e = WLSEstimator(net, noise_cfg)
        self.noise = noise_cfg
        self.topo = e.topology(e.default_closed)
        self.ns = self.topo["ns"]
        self.i_base_ka = e.base_mva / (np.sqrt(3.0) * float(net.bus.vn_kv.iloc[0]))
        self.n_bus = e.n_bus
        self.lines = np.flatnonzero(e.default_closed)       # radial (in-service) branch indices
        nl = len(e.load_buses)
        self.kind = np.concatenate([e.meas_kind, ["i_ka"] * len(self.lines)])
        self.bus_id = np.concatenate([e.meas_bus_id, [None] * len(self.lines)]).astype(object)
        self.branch_id = np.array([None] * (self.n_bus + 2 * nl) + [pp_to_branch(i) for i in self.lines], dtype=object)
        self.device = np.array([dmap.device_for_bus(b) if b is not None else dmap.branch_device[br]
                                for b, br in zip(self.bus_id, self.branch_id)], dtype=object)
        self.slot = {k: i for i, k in enumerate(zip(self.kind, self.bus_id, self.branch_id))}

    def split(self, x):
        Va = np.zeros(self.n_bus)
        Va[self.ns] = x[:len(self.ns)]
        return Va, x[len(self.ns):]

    def readings(self, x: np.ndarray) -> np.ndarray:
        e = self.est
        Va, Vm = self.split(x)
        h, _ = e._h_and_H(Va, Vm, self.topo)
        h = h.copy()
        h[e.meas_kind != "vm_pu"] *= -e.base_mva                   # injection p.u. -> load MW / MVAr
        V = Vm * np.exp(1j * Va)
        f, t = e.f_bus[self.lines], e.t_bus[self.lines]
        return np.concatenate([h, np.abs(e.y_line[self.lines] * (V[f] - V[t])) * self.i_base_ka])

    def sigma(self, r: np.ndarray) -> np.ndarray:
        rel = np.where(self.kind == "p_mw", self.noise["p_mw_rel_std"],
                       np.where(self.kind == "q_mvar", self.noise["q_mvar_rel_std"], self.noise.get("i_ka_rel_std", 0.015)))
        return np.where(self.kind == "vm_pu", self.noise["vm_pu_std"], np.maximum(rel * np.abs(r), 1e-6))

    def estimate(self, frame: pd.DataFrame) -> np.ndarray | None:
        """The attacker's own WLS estimate from the readings of one time step."""
        z, sig, avail = self.est.measurement_vector(frame)
        res = self.est.estimate(z, sig, avail)
        if not res.converged:
            return None
        Va, Vm = self.est._x0
        return np.concatenate([Va[self.ns], Vm])

    def vm_index(self, bus: str) -> int:
        return len(self.ns) + bus_to_pp(bus)

    def power_flow(self, x: np.ndarray, scale: dict[int, float], tol: float = 1e-10) -> np.ndarray:
        """State with the same slack voltage and the injections of x, except bus b's scaled by scale[b]."""
        e, ns, lb = self.est, self.ns, self.est.load_buses
        Va, Vm = self.split(x)
        S0 = (Vm * np.exp(1j * Va)) * np.conj(self.topo["Ybus"] @ (Vm * np.exp(1j * Va)))
        goal = S0[lb].copy()
        for b, s in scale.items():
            goal[np.searchsorted(lb, b)] *= s
        Va, Vm = Va.copy(), Vm.copy()
        nb, nth = len(lb), len(ns)
        cols = np.concatenate([np.arange(nth), nth + ns])          # unknowns: angles and |V| of non-slack buses
        for _ in range(20):
            h, H = e._h_and_H(Va, Vm, self.topo)
            mis = np.concatenate([h[self.n_bus:self.n_bus + nb] - goal.real, h[self.n_bus + nb:] - goal.imag])
            if np.max(np.abs(mis)) < tol:
                break
            dx = np.linalg.solve(H[self.n_bus:][:, cols], -mis)
            Va[ns] += dx[:nth]
            Vm[ns] += dx[nth:]
        return np.concatenate([Va[ns], Vm])

    def fake_state(self, x: np.ndarray, spec: StealthySpec, frac: float) -> np.ndarray:
        if spec.mode == "local":
            xf = x.copy()
            for b in spec.target_buses:
                xf[self.vm_index(b)] *= 1.0 + frac * spec.delta
            return xf
        m = 1.0 + frac * (spec.load_multiplier - 1.0)
        return self.power_flow(x, {bus_to_pp(b): m for b in spec.target_buses})

    def change(self, x: np.ndarray, spec: StealthySpec, frac: float) -> np.ndarray:
        """Reading changes the attack needs at this step (0 for readings it leaves alone)."""
        r0 = self.readings(x)
        a = self.readings(self.fake_state(x, spec, frac)) - r0
        if spec.only_voltage:
            a[~np.isin(self.bus_id, spec.target_buses) | (self.kind != "vm_pu")] = 0.0
        elif spec.mode == "load":
            a[np.abs(a) < spec.min_change_sigma * self.sigma(r0)] = 0.0
        a[np.abs(a) < 1e-12] = 0.0
        return a


def apply_stealthy_fdi(observed: pd.DataFrame, net, dmap: DeviceMap, noise_cfg: dict,
                       spec: StealthySpec) -> tuple[pd.DataFrame, dict]:
    """Falsify the observed readings during the attack window. Returns (observed, audit)."""
    model = ReadingModel(net, noise_cfg, dmap)
    secured = np.isin(model.device, list(spec.secured_devices))
    out = observed.copy()
    audit = {"steps_active": 0, "devices_altered": set(), "devices_needed": set(), "readings_altered": 0,
             "readings_rejected": 0, "max_rejected_sigma": 0.0, "max_load_ratio": 1.0, "min_reported_load_mw": None,
             "target_vm_shift_pu": 0.0}
    for t, frame in observed.groupby("time", sort=True):
        frac = spec.factor(float(t))
        if frac == 0.0:
            continue
        x = model.estimate(frame)
        if x is None:
            continue
        a = model.change(x, spec, frac)
        changed = a != 0.0
        apply, rejected = changed & ~secured, changed & secured   # authenticated data cannot be altered
        if rejected.any():
            r0 = model.readings(x)
            audit["max_rejected_sigma"] = max(audit["max_rejected_sigma"],
                                              float(np.max(np.abs(a[rejected]) / model.sigma(r0)[rejected])))
        audit["steps_active"] += 1
        audit["readings_altered"] = max(audit["readings_altered"], int(apply.sum()))
        audit["readings_rejected"] = max(audit["readings_rejected"], int(rejected.sum()))
        audit["devices_altered"] |= set(model.device[apply])
        audit["devices_needed"] |= set(model.device[changed])
        r0 = model.readings(x)
        load = np.isin(model.kind, ("p_mw",))
        fake = r0 + np.where(apply, a, 0.0)
        ratio = np.abs(fake[load]) / np.maximum(np.abs(r0[load]), 1e-6)
        audit["max_load_ratio"] = max(audit["max_load_ratio"], float(ratio.max()))
        lo = float(fake[load].min())
        audit["min_reported_load_mw"] = lo if audit["min_reported_load_mw"] is None else min(audit["min_reported_load_mw"], lo)
        k = model.vm_index(spec.target_buses[0]) - len(model.ns)
        audit["target_vm_shift_pu"] = min(audit["target_vm_shift_pu"], float(a[k])) if a[k] < 0 else max(audit["target_vm_shift_pu"], float(a[k]))
        for r, m, b, br in zip(frame.index, frame.measurement, frame.bus_id, frame.branch_id):
            s = model.slot.get((m, b if isinstance(b, str) else None, br if m == "i_ka" else None))
            if s is not None and apply[s]:
                out.at[r, "value"] = out.at[r, "value"] + a[s]
    audit["devices_altered"] = sorted(audit["devices_altered"])
    audit["devices_needed"] = sorted(audit["devices_needed"])
    return out, audit
