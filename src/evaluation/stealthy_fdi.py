"""Experiment E10: stealthy (residual-evading) false data injection, and an authenticated-meter defence.

E10.1 - the vulnerability. On every load bus the same target-voltage falsification is run three ways:
  - naive        : forge only the target bus voltage reading (the classic single-meter FDI);
  - stealthy_local: the textbook Liu attack - shift the state and forge the few readings that depend on it;
  - stealthy_load : forge a *consistent fake load change*, so every forged reading stays physically plausible.
The frozen TEG-COR pipeline (challenge_full) classifies each run. The naive attack is caught on its residuals;
both stealthy attacks pass the physical detector. The local attack does so only by posting absurd load readings
(tens of times nominal, or negative); the load attack keeps every reading within normal bounds.

E10.2 - the defence. A fraction of the IEDs are *authenticated* end to end (e.g. IEC 62351), so the attacker
cannot forge them. The control centre cross-checks the trusted meters against its state estimate without letting
bad-data removal discard them: a stealthy attack that needs to move a trusted meter leaves an irremovable
normalized residual. We sweep the authenticated fraction with random meter placement and measure detection.
"""
from __future__ import annotations

import copy
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.physical_detector import WLSEstimator, branch_to_pp
from src.detection.pipeline import load_detector_config, load_threshold, run_detectors
from src.simulation.scenario import load_config, run_scenario
from src.telemetry.cyber_emulator import received_telemetry
from src.topology.asset_mapping import DeviceMap, bus_to_pp
from src.topology.ieee33 import load_network

RESULTS = Path("data/results/stealthy_fdi")
START, DURATION, RAMP = 60.0, 60.0, 20.0
WIN = (80.0, 120.0)                       # settled part of the attack window, for summarising residuals
DELTA = -0.03                             # target voltage falsification for the matched naive / local attacks
LOAD_MULT = 3.0                           # fake load multiplier for the plausible stealthy attack
PERSIST = 3                               # consecutive steps a cross-check residual must persist to alarm
FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


# ---------- scenario construction ----------

def _base() -> dict:
    cfg = load_config("config/my_fault.yaml")
    cfg["actions"] = []
    cfg["simulation"]["mode"] = "cyber_attack"
    return cfg


def _action(kind: str, bus: str, secured=()) -> dict:
    common = {"target_bus": bus, "start": START, "duration": DURATION, "ramp_seconds": RAMP,
              "secured_devices": list(secured)}
    if kind == "naive":
        return {"type": "STEALTHY_FDI", "mode": "local", "delta": DELTA, "only_voltage": True, **common}
    if kind == "stealthy_local":
        return {"type": "STEALTHY_FDI", "mode": "local", "delta": DELTA, **common}
    if kind == "stealthy_load":
        return {"type": "STEALTHY_FDI", "mode": "load", "load_multiplier": LOAD_MULT, **common}
    raise ValueError(kind)


# ---------- authenticated-meter cross-check ----------

def analyze_received(est: WLSEstimator, received: pd.DataFrame, secured_buses: set[str], target_bus: str,
                     tau: float, window=WIN, persistence: int = PERSIST) -> tuple[bool, float, float]:
    """Run the control centre's state estimate over the received telemetry.

    Returns (authenticated cross-check alarm, peak trusted-meter residual in sigma, median |V| it estimates for
    the target bus in the settled window). The cross-check is the largest normalized residual on the trusted
    meters without bad-data removal: trusted readings cannot be forged, so a stealthy attack that needs to move
    one leaves an irremovable residual. The target |V| shows how far the forged data actually displaced the
    control centre's belief - near zero when the attack was prevented (its meters were authenticated)."""
    slots = np.flatnonzero(np.isin(est.meas_bus_id, list(secured_buses)))
    target_pp = bus_to_pp(target_bus)
    closed = est.default_closed.copy()
    est._x0 = None
    peak, run, alarm, vm = 0.0, 0, False, []
    for t, frame in received.groupby("time", sort=True):
        ls = frame[frame.measurement == "line_closed"]
        for br, v in zip(ls.branch_id, ls.value):
            closed[branch_to_pp(br)] = v > 0.5
        z, sig, avail = est.measurement_vector(frame)
        res = est.estimate(z, sig, avail, closed, float(t))
        if slots.size:
            here = slots[avail[slots]]
            stat = float(np.max(np.abs(res.r_norm[here]))) if res.converged and here.size else 0.0
            peak = max(peak, stat)
            run = run + 1 if stat > tau else 0
            alarm = alarm or run >= persistence
        if res.converged and window[0] <= float(t) < window[1] and est._x0 is not None:
            vm.append(est._x0[1][target_pp])
    return alarm, peak, float(np.median(vm)) if vm else float("nan")


# ---------- a single run ----------

_CACHE: dict = {}


def _static():
    if "net" not in _CACHE:
        net = load_network()
        _CACHE["net"], _CACHE["dmap"] = net, DeviceMap(net)
        _CACHE["det"] = load_detector_config()
        _CACHE["tau"] = load_threshold(_CACHE["det"])
    return _CACHE["net"], _CACHE["dmap"], _CACHE["det"], _CACHE["tau"]


def _models():
    if "model" not in _CACHE:
        from src.incident.analyzer import load_models
        _CACHE["model"] = load_models("challenge_full")
    return _CACHE["model"]


def _phys_window(res, dmap, det, tau):
    """(physical events, median J/dof in the settled window, received telemetry frame)."""
    received = received_telemetry(res.observed_telemetry, res.packets, dmap)
    r = run_detectors(res.observed_telemetry, res.packets, det, tau)
    phys = sum(1 for e in r.events if e.layer == "physical")
    s = r.residuals
    w = (s.time >= WIN[0]) & (s.time < WIN[1])
    jd = float(np.nanmedian(s.J[w] / s.dof[w])) if w.any() else float("nan")
    return phys, jd, received


def _secured_buses(secured_devices, dmap) -> set[str]:
    return {dmap.ied_bus[d] for d in secured_devices if d in dmap.ied_bus}


def run_vulnerability(job: tuple[str, str]) -> dict:
    """One E10.1 run: (attack kind, target bus) classified by the frozen pipeline."""
    from src.incident.analyzer import analyze_run
    kind, bus = job
    net, dmap, det, tau = _static()
    model, localizer = _models()
    limits = {"min": 0.95, "max": 1.05}
    cfg = _base()
    cfg["experiment"]["name"] = f"e10_{kind}_{bus}"
    cfg["actions"] = [_action(kind, bus)]
    res = run_scenario(cfg)
    phys, jd, _ = _phys_window(res, dmap, det, tau)
    info = (res.attack_truth.attrs.get("stealthy_fdi") or [{}])[0]
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d) / "run"
        (rd / "observed").mkdir(parents=True)
        res.observed_telemetry.to_parquet(rd / "observed/observed_telemetry.parquet", index=False)
        res.packets.to_parquet(rd / "observed/packets.parquet", index=False)
        analysis = analyze_run(rd, cfg["experiment"]["name"], model, localizer, limits)
    non_benign = [a for a in analysis.incidents if a.record["detection"]["incident_class"] != "BENIGN"]
    best = max(non_benign, key=lambda a: a.record["detection"]["incident_probability"], default=None)
    rec = best.record["detection"] if best else {}
    return {"experiment": "E10.1", "attack": kind, "target_bus": bus, "phys_events": phys, "J_over_dof": jd,
            "verdict": rec.get("incident_class", "BENIGN"), "attack_type": rec.get("attack_type", "NONE"),
            "probability": round(rec.get("incident_probability", 0.0), 3),
            "detected": bool(phys > 0 or rec.get("incident_class", "BENIGN") != "BENIGN"),
            "devices_altered": len(info.get("devices_altered", [])),
            "max_load_ratio": round(info.get("max_load_ratio", 1.0), 1),
            "min_reported_load_mw": round(info.get("min_reported_load_mw") or 0.0, 3),
            "target_vm_shift_pu": round(info.get("target_vm_shift_pu", 0.0), 4)}


def run_defense(job: tuple[str, float, int]) -> dict:
    """One E10.2 run: plausible stealthy attack with a random authenticated-meter placement."""
    bus, fraction, seed = job
    net, dmap, det, tau = _static()
    ieds = sorted(dmap.ied_bus)
    k = int(round(fraction * len(ieds)))
    rng = np.random.default_rng(seed)
    secured = sorted(rng.choice(ieds, k, replace=False)) if k else []
    cfg = _base()
    cfg["experiment"]["name"] = f"e10d_{bus}_{int(fraction*100)}_{seed}"
    cfg["actions"] = [_action("stealthy_load", bus, secured)]
    res = run_scenario(cfg)
    phys, jd, received = _phys_window(res, dmap, det, tau)
    est = WLSEstimator(net, det["physical"]["sensor_sigma"])
    alarm, peak, vm_est = analyze_received(est, received, _secured_buses(secured, dmap), bus, tau)
    gt = res.ground_truth
    w = (gt.time >= WIN[0]) & (gt.time < WIN[1]) & (gt.bus_id == bus) & (gt.measurement == "vm_pu")
    vm_true = float(gt.loc[w, "value"].median())
    displacement = abs(vm_est - vm_true) if np.isfinite(vm_est) else 0.0
    detected = bool(alarm or phys > 0)
    effective = displacement >= 0.01                        # attack actually moved the control centre's belief
    return {"experiment": "E10.2", "target_bus": bus, "fraction": fraction, "placement_seed": seed,
            "n_secured": len(secured), "phys_events": phys, "cross_check_detected": bool(alarm),
            "peak_cross_sigma": round(peak, 2), "displacement_pu": round(displacement, 4),
            "attack_effective": bool(effective), "detected": detected,
            "adversary_success": bool(effective and not detected),
            "defense_success": bool(detected or not effective)}


# ---------- drivers ----------

def _run(fn, jobs, workers):
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, jobs))
    return [fn(j) for j in jobs]


def run_e10(workers: int = 4, buses: int = 32, placements: int = 8) -> dict:
    """Run both parts of E10 and write the result tables. Returns a short summary."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_buses = [f"BUS-{n}" for n in range(2, 2 + min(buses, 32))]

    jobs1 = [(kind, b) for b in all_buses for kind in ("naive", "stealthy_local", "stealthy_load")]
    df1 = pd.DataFrame(_run(run_vulnerability, jobs1, workers))
    df1.to_csv(RESULTS / "e10_1_vulnerability.csv", index=False)

    # Defend only where a plausible attack is a real threat: it displaces the target voltage by >= 1%.
    sl = df1[df1.attack == "stealthy_load"]
    def_buses = sorted(sl.loc[sl.target_vm_shift_pu.abs() >= 0.01, "target_bus"],
                       key=lambda b: int(b.split("-")[1])) or all_buses
    jobs2 = [(b, f, s) for b in def_buses for f in FRACTIONS for s in range(placements)]
    df2 = pd.DataFrame(_run(run_defense, jobs2, workers))
    df2.to_csv(RESULTS / "e10_2_defense.csv", index=False)

    detect = df1.groupby("attack").detected.mean().to_dict()
    g = df2.groupby("fraction")
    summary = {"e10_1_detection_rate": {k: round(v, 3) for k, v in detect.items()},
               "e10_1_plausibility_max_load_ratio": {
                   k: round(df1.query("attack==@k").max_load_ratio.max(), 1)
                   for k in ("naive", "stealthy_local", "stealthy_load")},
               "e10_2_adversary_success_by_fraction": g.adversary_success.mean().round(3).to_dict(),
               "e10_2_defense_success_by_fraction": g.defense_success.mean().round(3).to_dict(),
               "e10_2_detected_by_fraction": g.detected.mean().round(3).to_dict(),
               "e10_2_defense_buses": def_buses,
               "n_runs": {"e10_1": len(df1), "e10_2": len(df2)}}
    import json
    (RESULTS / "e10_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------- E10.3: the aware (adaptive) attacker ----------

def _aware_setup():
    """Benign operating point, the attacker's reading model, and the V/P/Q measurement Jacobian (computed once).

    The Jacobian depends only on the operating point, not on which meters are authenticated, so it is reused for
    every placement."""
    from src.attacks.stealthy_fdi import ReadingModel
    net, dmap, det, tau = _static()
    base = _base()
    base["actions"] = []
    res = run_scenario(base)
    model = ReadingModel(net, det["physical"]["sensor_sigma"], dmap)
    frame = res.observed_telemetry[res.observed_telemetry.time == 70.0]
    x = model.estimate(frame)
    vpq = np.flatnonzero(np.isin(model.kind, ("vm_pu", "p_mw", "q_mvar")))   # the residual check uses V/P/Q only
    r0 = model.readings(x)
    eps = 1e-6
    J = np.empty((vpq.size, len(x)))
    for j in range(len(x)):
        dx = x.copy()
        dx[j] += eps
        J[:, j] = (model.readings(dx)[vpq] - r0[vpq]) / eps
    return model, x, J, model.bus_id[vpq], dmap


def aware_attackable(J: np.ndarray, row_bus: np.ndarray, vm_index, target_bus: str,
                     secured_buses: set[str], tol: float = 1e-6) -> bool:
    """Can an attacker who knows the authenticated set still move the target bus's voltage while leaving every
    authenticated V/P/Q reading unchanged? True iff the target-voltage direction is not fully determined by the
    authenticated measurements (a rank test on their Jacobian)."""
    Js = J[np.isin(row_bus, list(secured_buses))]
    e_t = np.zeros(J.shape[1])
    e_t[vm_index(target_bus)] = 1.0
    if Js.shape[0] == 0:
        return True
    return bool(np.linalg.matrix_rank(np.vstack([Js, e_t]), tol=tol) > np.linalg.matrix_rank(Js, tol=tol))


def run_aware_attacker(placements: int = 8) -> dict:
    """E10.3: over the same buses, fractions and random placements as E10.2, the share of cases where an aware
    attacker can still find a stealthy attack that avoids the authenticated meters. Fast (one Jacobian, then
    rank tests), so no process pool."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    model, x, J, row_bus, dmap = _aware_setup()
    ieds = sorted(dmap.ied_bus)
    p2 = RESULTS / "e10_2_defense.csv"
    buses = (sorted(pd.read_csv(p2).target_bus.unique(), key=lambda b: int(b.split("-")[1]))
             if p2.exists() else [f"BUS-{n}" for n in range(2, 34)])
    rows = []
    for bus in buses:
        for f in FRACTIONS:
            k = int(round(f * len(ieds)))
            for s in range(placements):                     # same placement rule as E10.2 (run_defense)
                secured = sorted(np.random.default_rng(s).choice(ieds, k, replace=False)) if k else []
                rows.append({"target_bus": bus, "fraction": f, "placement_seed": s, "n_secured": len(secured),
                             "attackable": aware_attackable(J, row_bus, model.vm_index, bus,
                                                            _secured_buses(secured, dmap))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e10_3_aware.csv", index=False)
    curve = df.groupby("fraction").attackable.mean().round(3).to_dict()
    summary = {"n_runs": len(df), "buses": buses,
               "e10_3_aware_attackable_by_fraction": curve,
               "own_meter_blocks": "securing a target's own IED always blocks the aware attack on that bus"}
    import json
    (RESULTS / "e10_3_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
