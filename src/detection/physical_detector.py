"""Physical-layer detector (spec Section 7.1).

1. Topology processor: breaker states from line_closed telemetry (last known value when a packet is
   missing) give the energized island fed from BUS-1.
2. AC Weighted-Least-Squares state estimation per step over the received telemetry of energized buses
   (V at every bus, P/Q injections at load buses), with normalized residuals
   r_N = r / sqrt(Omega_ii) and J_t = sum(r^2 / sigma^2) ~ chi2(k), k = m - n.
3. Bus-voltage step detection between consecutive received samples: voltage_step, bus_deenergized,
   bus_reenergized.
The network model (line impedances, theta_t in the spec) is known; only observed data is read.
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import chi2, norm

from src.topology.asset_mapping import branch_to_pp, pp_to_bus

# Redundancy Omega_ii / R_ii below which a measurement counts as critical: nothing else can check it, so its
# normalized residual would be rounding noise.
MIN_REDUNDANCY = 1e-8
SE_MEASUREMENTS = ("vm_pu", "p_mw", "q_mvar")
DEENERGIZED_PU = 0.5


@dataclass
class StepResult:
    time: float
    J: float
    dof: int
    p_value: float
    r_norm: np.ndarray      # per measurement slot (0 where unavailable, de-energized or critical)
    h: np.ndarray           # estimated measurement values (p.u., injection convention)
    converged: bool
    n_energized: int


def sidak_threshold(alpha: float, m: int) -> float:
    """|z| threshold giving family-wise false-alarm probability alpha over m standard-normal statistics."""
    return float(norm.isf((1.0 - (1.0 - alpha) ** (1.0 / m)) / 2.0))


def familywise_confidence(max_abs_z: float, m: int) -> float:
    """1 - P(max |z| over m independent N(0,1) >= observed) under normal operation (Sidak)."""
    return float((1.0 - 2.0 * norm.sf(max_abs_z)) ** max(m, 1))


class WLSEstimator:
    """Gauss-Newton AC state estimator over the energized part of the 33-bus feeder."""

    def __init__(self, net, noise_cfg: dict):
        self.noise = noise_cfg
        self.base_mva = float(net.sn_mva)
        self.n_bus = len(net.bus)
        self.slack = int(net.ext_grid.bus.iloc[0])
        vn = float(net.bus.vn_kv.iloc[0])
        if (net.line[["c_nf_per_km"]].abs() > 0).any().any() or len(net.trafo) or len(net.shunt):
            raise NotImplementedError("Ybus builder assumes series-only lines, no transformers or shunts")
        z = (net.line.r_ohm_per_km + 1j * net.line.x_ohm_per_km) * net.line.length_km / net.line.parallel
        self.y_line = (1.0 / (z / (vn ** 2 / self.base_mva))).to_numpy()
        self.f_bus, self.t_bus = net.line.from_bus.to_numpy(), net.line.to_bus.to_numpy()
        self.default_closed = net.line.in_service.to_numpy().astype(bool)
        self.load_buses = np.array(sorted(net.load.bus.unique()))
        # Power injection is measured at every non-slack bus: a telemetry reading where there is load, and a
        # known-zero pseudo-measurement where there is none (so a feeder with zero-injection buses, like the IEEE
        # 69-bus, stays observable). On a feeder where every non-slack bus has load (the IEEE 33-bus) the two sets
        # coincide and this is identical to measuring only the load buses.
        self.inj_buses = np.array([b for b in range(self.n_bus) if b != self.slack])
        self.is_pseudo = ~np.isin(self.inj_buses, self.load_buses)     # zero-injection buses (no telemetry)
        ni = len(self.inj_buses)
        self.meas_kind = np.array(["vm_pu"] * self.n_bus + ["p_mw"] * ni + ["q_mvar"] * ni)
        self.meas_bus = np.concatenate([np.arange(self.n_bus), self.inj_buses, self.inj_buses])
        self.meas_bus_id = np.array([pp_to_bus(b) for b in self.meas_bus])
        self.pseudo = np.concatenate([np.zeros(self.n_bus, bool), self.is_pseudo, self.is_pseudo])
        self.m_full = len(self.meas_kind)
        self._topo_cache: dict = {}
        self._x0 = None
        self._x0_key = None

    # ---------- topology ----------
    def ybus(self, closed: np.ndarray) -> sp.csr_matrix:
        f, t, y = self.f_bus[closed], self.t_bus[closed], self.y_line[closed]
        rows = np.concatenate([f, t, f, t])
        cols = np.concatenate([f, t, t, f])
        vals = np.concatenate([y, y, -y, -y])
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.n_bus, self.n_bus))

    def topology(self, closed: np.ndarray) -> dict:
        key = closed.tobytes()
        if key not in self._topo_cache:
            g = nx.Graph()
            g.add_nodes_from(range(self.n_bus))
            g.add_edges_from(zip(self.f_bus[closed], self.t_bus[closed]))
            energized = np.array(sorted(nx.node_connected_component(g, self.slack)))
            self._topo_cache[key] = {
                "Ybus": self.ybus(closed).toarray(), "E": energized,
                "ns": np.array([b for b in energized if b != self.slack]),
                "slot_on": np.isin(self.meas_bus, energized),
            }
        return self._topo_cache[key]

    # ---------- measurements ----------
    def measurement_vector(self, frame: pd.DataFrame):
        """z (p.u., injection convention), sigma and availability mask for one time step."""
        f = frame[frame.measurement.isin(SE_MEASUREMENTS)]
        lut = {(b, m): v for b, m, v in zip(f.bus_id, f.measurement, f.value)}
        raw = np.array([lut.get((bid, k), np.nan) for bid, k in zip(self.meas_bus_id, self.meas_kind)])
        raw[self.pseudo] = 0.0                              # zero-injection pseudo-measurements carry no telemetry
        avail = ~np.isnan(raw)
        z = np.nan_to_num(raw.copy())
        sig = np.full_like(z, self.noise["vm_pu_std"])
        for kind, key in (("p_mw", "p_mw_rel_std"), ("q_mvar", "q_mvar_rel_std")):
            s = self.meas_kind == kind
            z[s] = -z[s] / self.base_mva                    # load consumption -> bus injection
            sig[s] = np.maximum(self.noise[key] * np.abs(z[s]), 1e-7)
        sig[self.pseudo] = self.noise.get("pseudo_inj_std", 1e-4)      # known-zero injection, held tightly
        return z, sig, avail

    def to_engineering(self, slot: int, value: float) -> float:
        return value if self.meas_kind[slot] == "vm_pu" else -value * self.base_mva

    def _h_and_H(self, Va, Vm, topo):
        Y, E, ns = topo["Ybus"], topo["E"], topo["ns"]
        V = Vm * np.exp(1j * Va)
        I = Y @ V
        S = V * np.conj(I)
        # Dense form of pypower dSbus_dV: far cheaper than sparse products for 33 buses.
        U = V / np.abs(V)
        dS_dVm = V[:, None] * np.conj(Y * U) + np.diag(np.conj(I) * U)
        dS_dVa = 1j * V[:, None] * np.conj(np.diag(I) - Y * V)
        lb = self.inj_buses
        h = np.concatenate([Vm, S.real[lb], S.imag[lb]])
        nth = len(ns)
        H = np.zeros((self.m_full, nth + len(E)))
        H[E, nth + np.arange(len(E))] = 1.0
        nb, n = len(lb), self.n_bus
        H[n:n + nb, :nth] = dS_dVa.real[np.ix_(lb, ns)]
        H[n:n + nb, nth:] = dS_dVm.real[np.ix_(lb, E)]
        H[n + nb:, :nth] = dS_dVa.imag[np.ix_(lb, ns)]
        H[n + nb:, nth:] = dS_dVm.imag[np.ix_(lb, E)]
        return h, H

    def estimate(self, z, sig, avail, closed=None, time: float = 0.0, tol: float = 1e-9,
                 max_iter: int = 20) -> StepResult:
        closed = self.default_closed if closed is None else np.asarray(closed, bool)
        topo = self.topology(closed)
        E, ns = topo["E"], topo["ns"]
        a = np.flatnonzero(avail & topo["slot_on"])
        n_states = len(ns) + len(E)
        dof = len(a) - n_states
        empty = np.zeros(self.m_full)
        if dof < 0:
            return StepResult(time, np.nan, dof, np.nan, empty, empty, False, len(E))
        w = 1.0 / sig[a]
        key = closed.tobytes()
        if self._x0 is not None and self._x0_key == key:
            Va, Vm = self._x0[0].copy(), self._x0[1].copy()
        else:
            # Buses outside the energized island keep a 1.0 p.u. placeholder: they are islanded in Ybus, are
            # not states, and their rows are excluded, but 0 V would make dS/dV divide by zero.
            Va, Vm = np.zeros(self.n_bus), np.ones(self.n_bus)
        converged = False
        try:
            for _ in range(max_iter):
                h, H = self._h_and_H(Va, Vm, topo)
                Q, Rq = np.linalg.qr(w[:, None] * H[a])     # avoids squaring the condition number
                dx = np.linalg.solve(Rq, Q.T @ (w * (z[a] - h[a])))
                Va[ns] += dx[:len(ns)]
                Vm[E] += dx[len(ns):]
                if np.max(np.abs(dx)) < tol:
                    converged = True
                    break
            h, H = self._h_and_H(Va, Vm, topo)
            Q, _ = np.linalg.qr(w[:, None] * H[a])
        except np.linalg.LinAlgError:          # unobservable with the measurements that arrived
            self._x0 = None
            return StepResult(time, np.nan, dof, np.nan, empty, empty, False, len(E))
        r = z[a] - h[a]
        redundancy = 1.0 - np.sum(Q ** 2, axis=1)      # Omega_ii / R_ii
        critical = redundancy < MIN_REDUNDANCY
        rn = np.zeros(self.m_full)
        rn[a] = np.where(critical, 0.0, r * w / np.sqrt(np.where(critical, 1.0, redundancy)))
        J = float(np.sum((r * w) ** 2))
        if converged:
            self._x0, self._x0_key = (Va, Vm), key
        return StepResult(time, J, dof, float(chi2.sf(J, dof)) if dof > 0 else np.nan, rn, h, converged, len(E))


def residual_series(est: WLSEstimator, received: pd.DataFrame, tau_r: float | None = None,
                    max_bad: int = 3) -> pd.DataFrame:
    """Per-step summary over received telemetry: J_t, p-value, max |r_N| and where it occurred.

    With tau_r given, bad data are identified by iterative largest-normalized-residual removal: flag the
    worst measurement, drop it, re-estimate, and repeat (up to max_bad) while max |r_N| > tau_r. This finds
    several manipulated measurements in one step instead of only the largest. `flags` lists them.
    """
    closed = est.default_closed.copy()
    rows = []
    for t, frame in received.groupby("time", sort=True):
        ls = frame[frame.measurement == "line_closed"]
        for br, v in zip(ls.branch_id, ls.value):       # topology processor: keep last known state
            closed[branch_to_pp(br)] = v > 0.5
        z, sig, avail = est.measurement_vector(frame)
        arrival = (dict(zip(zip(frame.bus_id, frame.measurement), frame.arrival_time))
                   if "arrival_time" in frame else {})
        observed = dict(zip(zip(frame.bus_id, frame.measurement), frame.value))
        res = est.estimate(z, sig, avail, closed, float(t))
        first, flags, work = res, [], avail.copy()
        while tau_r is not None and res.converged and len(flags) < max_bad:
            i = int(np.argmax(np.abs(res.r_norm)))
            if abs(res.r_norm[i]) <= tau_r:
                break
            key = (est.meas_bus_id[i], est.meas_kind[i])
            flags.append({"bus_id": key[0], "measurement": key[1], "abs_rn": float(abs(res.r_norm[i])),
                          "observed": float(observed.get(key, np.nan)),
                          "expected": float(est.to_engineering(i, res.h[i])),
                          "arrival": float(arrival.get(key, t)), "m_available": int(work.sum())})
            work[i] = False
            res = est.estimate(z, sig, work, closed, float(t))
        i = int(np.argmax(np.abs(first.r_norm)))
        key = (est.meas_bus_id[i], est.meas_kind[i])
        rows.append({
            "time": float(t), "J": first.J, "dof": first.dof, "chi2_p": first.p_value,
            "m_available": int(avail.sum()), "n_energized": first.n_energized,
            "max_abs_rn": float(abs(first.r_norm[i])), "top_bus_id": key[0], "top_measurement": key[1],
            "top_observed": float(observed.get(key, np.nan)),
            "top_expected": est.to_engineering(i, first.h[i]) if first.converged else np.nan,
            "top_arrival": float(arrival.get(key, t)), "converged": first.converged,
            "J_after_removal": res.J, "flags": flags,
        })
    return pd.DataFrame(rows)


def detect_physical(series: pd.DataFrame, tau_r: float, persistence: int) -> list[dict]:
    """Residual detections: a bus flagged (|r_N| > tau_r) for `persistence` consecutive steps.

    Uses the per-step `flags` from iterative removal when present, else the single largest residual.
    """
    out, runs = [], {}
    for row in series.itertuples():
        if hasattr(row, "flags") and isinstance(row.flags, (list, np.ndarray)):
            flags = list(row.flags)
        elif row.converged and row.max_abs_rn > tau_r:
            flags = [{"bus_id": row.top_bus_id, "measurement": row.top_measurement, "abs_rn": row.max_abs_rn,
                      "observed": row.top_observed, "expected": row.top_expected, "arrival": row.top_arrival,
                      "m_available": row.m_available}]
        else:
            flags = []
        best = {}
        for f in flags:                      # one flag per bus per step: its largest residual
            if f["abs_rn"] > tau_r and (f["bus_id"] not in best or f["abs_rn"] > best[f["bus_id"]]["abs_rn"]):
                best[f["bus_id"]] = f
        runs = {b: runs.get(b, 0) + 1 for b in best}
        for bus, f in best.items():
            if runs[bus] < persistence:
                continue
            out.append({
                "event_time": row.time, "arrival_time": f["arrival"],
                "event_type": "voltage_residual_high" if f["measurement"] == "vm_pu" else "power_residual_high",
                "bus_id": bus, "observed_value": f["observed"], "expected_value": f["expected"],
                "anomaly_score": f["abs_rn"],
                "confidence": familywise_confidence(f["abs_rn"], int(f["m_available"])),
                "detail": {"measurement": f["measurement"], "J": row.J, "dof": row.dof,
                           "chi2_p": row.chi2_p, "consecutive_steps": runs[bus]},
            })
    return out


def detect_voltage_steps(received: pd.DataFrame, sigma_v: float, alpha: float) -> list[dict]:
    """Step changes of each bus voltage between consecutive received samples.

    A step must exceed sigma_v * sqrt(2) * Sidak(alpha, 33) so that, with sensor noise alone, the chance of
    any bus stepping in a given sample is alpha. Crossing DEENERGIZED_PU is reported as loss/restoration.
    """
    v = received[received.measurement == "vm_pu"].pivot_table(index="time", columns="bus_id", values="value")
    arrival = received[received.measurement == "vm_pu"].pivot_table(index="time", columns="bus_id",
                                                                    values="arrival_time")
    sd = sigma_v * np.sqrt(2.0)
    thr = sd * sidak_threshold(alpha, v.shape[1])
    prev = v.ffill().shift(1)
    out = []
    for bus in v.columns:
        cur, pre = v[bus], prev[bus]
        ok = cur.notna() & pre.notna()
        for t in cur.index[ok]:
            c, p = float(cur[t]), float(pre[t])
            if p >= DEENERGIZED_PU > c:
                etype, conf = "bus_deenergized", 1.0
            elif p < DEENERGIZED_PU <= c:
                etype, conf = "bus_reenergized", 1.0
            elif abs(c - p) > thr:
                etype, conf = "voltage_step", familywise_confidence(abs(c - p) / sd, v.shape[1])
            else:
                continue
            out.append({"event_time": float(t), "arrival_time": float(arrival.at[t, bus]), "event_type": etype,
                        "bus_id": bus, "observed_value": c, "expected_value": p,
                        "anomaly_score": abs(c - p) / sd, "confidence": conf,
                        "detail": {"delta_v_pu": c - p, "step_threshold_pu": thr}})
    return out
