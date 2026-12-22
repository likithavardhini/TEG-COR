"""Experiments E5 (clock errors), E7 (broken asset mapping) and E9 (runtime and memory).

The trained model is frozen; only the test runs' inputs are degraded.
"""
import copy
import ctypes
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.correlation.localizer import BusGeometry, bus_table, localization_metrics
from src.correlation.temporal_correlator import Window, window_events
from src.detection.pipeline import DetectionResult
from src.evaluation.metrics import add_misses, evaluate
from src.training.feature_builder import rows_from_detection

CLOCK_MS = (10, 50, 100, 250, 500)
MAP_FRACTIONS = (0.05, 0.10, 0.20)


# ---------- degradations ----------

def device_offsets(packets: pd.DataFrame) -> dict[str, float]:
    """Clock offset of each device as seen in its telemetry timestamps."""
    t = packets[packets.msg_type == "telemetry"]
    return (t.device_timestamp - t.sample_time).groupby(t.src).median().to_dict()


def skew_events(events: list, offsets: dict[str, float]) -> list:
    """Stamp every event with its own device's clock instead of the collector's."""
    out = []
    for e in events:
        t = max(0.0, e.event_time + offsets.get(e.asset_id, 0.0))
        out.append(e.model_copy(update={"event_time": t, "arrival_time": max(e.arrival_time, t)}))
    return out


def corrupt_mapping(dmap, fraction: float, mode: str, rng):
    """(device map, {device: bus or None}) with `fraction` of the IED entries missing or swapped around."""
    n = max(2, int(round(fraction * len(dmap.ied_bus))))
    picked = list(rng.choice(sorted(dmap.ied_bus), n, replace=False))
    change = {d: None if mode == "missing" else dmap.ied_bus[picked[(i + 1) % n]] for i, d in enumerate(picked)}
    bad = copy.copy(dmap)
    bad.bus_for_device = lambda d: change[d] if d in change else dmap.ied_bus.get(d)
    return bad, change


def remap_events(events: list, change: dict) -> list:
    return [e.model_copy(update={"bus_id": change[e.asset_id]}) if e.asset_id in change else e for e in events]


# ---------- workers ----------

def _score_rows(det: DetectionResult, label, cfg, t_max, net, dmap, corr, geo, cond: str):
    rows, _ = rows_from_detection(det, label, cfg, t_max, net, dmap, corr)
    tabs = [bus_table(window_events(det.events, Window(r["window_start"], r["trigger_time"], r["window_end"])), geo)
            if r["role"] == "incident" else None for r in rows]
    return [{**r, "condition": cond, "bus_table": t, "truth": set(label["affected_bus_ids"])} for r, t in zip(rows, tabs)]


def degrade_run(job: tuple) -> list[dict]:
    """Every E5 and E7 condition for one test run."""
    from src.detection.pipeline import _static, load_detector_config, load_threshold, run_detectors
    from src.graph.graph_builder import load_correlation_config
    from src.simulation.scenario import run_scenario

    run_dir, label, cfg = job
    net, dmap = _static()
    det_cfg, corr, geo = load_detector_config(), load_correlation_config(), BusGeometry(net)
    tau = load_threshold(det_cfg)
    out = []

    # E7 and the undegraded reference: the stored run
    obs = pd.read_parquet(Path(run_dir) / "observed" / "observed_telemetry.parquet")
    pk = pd.read_parquet(Path(run_dir) / "observed" / "packets.parquet")
    t_max = float(obs.time.max())
    res = run_detectors(obs, pk, det_cfg, tau, run_tag=label["campaign_id"])
    out += _score_rows(res, label, cfg, t_max, net, dmap, corr, geo, "reference")
    for mode in ("missing", "wrong"):
        for frac in MAP_FRACTIONS:
            rng = np.random.default_rng([label["seed"], 21, int(frac * 100), mode == "wrong"])
            bad, change = corrupt_mapping(dmap, frac, mode, rng)
            ev = remap_events(res.events, change)
            out += _score_rows(DetectionResult(ev, res.residuals, res.cyber_features), label, cfg, t_max, net, bad, corr,
                               geo, f"map_{mode}_{int(frac * 100)}")

    # E5: the same scenario re-simulated with larger clock offsets
    scenario = json.loads((Path(run_dir) / "ground_truth" / "labels.json").read_text(encoding="utf-8"))["config"]
    for ms in CLOCK_MS:
        sc = copy.deepcopy(scenario)
        sc["communication"]["clock_uncertainty_ms"] = float(ms)
        r = run_scenario(sc)
        offsets = device_offsets(r.packets)
        for setting in ("unaware", "configured"):      # does the operator know how bad the clocks are?
            d = copy.deepcopy(det_cfg)
            if setting == "configured":
                d["clock_uncertainty_ms"] = float(ms)
                d["cyber"]["timestamp_tolerance_ms"] = max(d["cyber"]["timestamp_tolerance_ms"], 4.0 * ms)
            x = run_detectors(r.observed_telemetry, r.packets, d, tau, run_tag=label["campaign_id"])
            x = DetectionResult(skew_events(x.events, offsets), x.residuals, x.cyber_features)
            out += _score_rows(x, label, cfg, t_max, net, dmap, corr, geo, f"clock_{setting}_{ms}")
    return out


def run_robustness(batch: str, labels: pd.DataFrame, model, localizer, cfg: dict, workers: int = 6, log=print) -> pd.DataFrame:
    jobs = [(str(Path("data/simulated") / batch / r["run_id"]), r, cfg)
            for r in labels[labels.split == "test"].to_dict("records")]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(degrade_run, jobs, chunksize=2), 1):
            rows += r
            if i % 30 == 0 or i == len(jobs):
                log(f"robustness [{i}/{len(jobs)}] {time.time() - t0:.0f}s")
    return score_conditions(pd.DataFrame(rows), model, localizer)


def score_conditions(table: pd.DataFrame, model, localizer) -> pd.DataFrame:
    from src.detection.pipeline import _static
    geo, out = BusGeometry(_static()[0]), []
    for cond, t in table.groupby("condition", sort=False):
        t = t[t.role.isin(["incident", "benign", "missed"])].reset_index(drop=True)
        m = evaluate(add_misses(t, model.predict(t)))
        a, miss = t[t.role == "incident"], t[t.role == "missed"]
        loc = localization_metrics(localizer.scores(list(a.bus_table)), list(a.truth), localizer.threshold, geo.hops,
                                   len(miss), sum(map(len, miss.truth)))
        out.append({"condition": cond, "windows": len(t), **{k: m[k] for k in (
            "accuracy", "macro_f1", "incident_recall", "benign_false_alarm_rate", "brier_multi")},
            "localization_f1": loc["f1"], "top1_exact": loc["top1_exact"], "mean_hop_error": loc["mean_hop_error"]})
    return pd.DataFrame(out).set_index("condition")


# ---------- E9 ----------

def peak_memory_mb() -> float:
    """Peak resident memory of this process."""
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                           "PagefileUsage", "PeakPagefileUsage")]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    if not get(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return float("nan")
    return c.PeakWorkingSetSize / 1e6


def profile(batch: str, inc: pd.DataFrame, labels: pd.DataFrame, model, localizer, n_runs: int = 30) -> dict:
    """Single-process wall-clock time of each stage on test runs."""
    from src.correlation.incident_features import incident_features
    from src.detection.pipeline import _static, load_detector_config, load_threshold, run_detectors
    from src.graph.graph_builder import load_correlation_config
    net, dmap = _static()
    det_cfg, corr, geo = load_detector_config(), load_correlation_config(), BusGeometry(net)
    tau = load_threshold(det_cfg)
    ids = [r for r in labels[labels.split == "test"].run_id if ((inc.run_id == r) & inc.triggered).any()]
    ids = ids[:: max(1, len(ids) // n_runs)][:n_runs]
    step_ms, feat_ms, pred_ms, loc_ms = [], [], [], []
    for rid in ids:
        d = Path("data/simulated") / batch / rid / "observed"
        obs, pk = pd.read_parquet(d / "observed_telemetry.parquet"), pd.read_parquet(d / "packets.parquet")
        t0 = time.perf_counter()
        res = run_detectors(obs, pk, det_cfg, tau)
        step_ms.append((time.perf_counter() - t0) * 1000 / obs.time.nunique())
        for r in inc[(inc.run_id == rid) & inc.triggered].itertuples():
            w = Window(r.window_start, r.trigger_time, r.window_end)
            t0 = time.perf_counter()
            f, _ = incident_features(res.events, res.residuals, res.cyber_features, w, net, dmap, corr, model.cfg["rules"])
            t1 = time.perf_counter()
            model.predict(pd.DataFrame([f]))
            t2 = time.perf_counter()
            localizer.scores([bus_table(window_events(res.events, w), geo)])
            feat_ms.append((t1 - t0) * 1000)
            pred_ms.append((t2 - t1) * 1000)
            loc_ms.append((time.perf_counter() - t2) * 1000)

    def s(x):
        return {"median_ms": float(np.median(x)), "p95_ms": float(np.percentile(x, 95)), "max_ms": float(np.max(x))}
    total = np.array(feat_ms) + pred_ms + loc_ms
    return {"runs": len(ids), "windows": len(feat_ms), "detectors_per_1s_step": s(step_ms), "graph_and_features_per_window": s(feat_ms),
            "classification_per_window": s(pred_ms), "localization_per_window": s(loc_ms), "total_per_window": s(total),
            "peak_memory_mb": peak_memory_mb()}
