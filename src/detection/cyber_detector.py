"""Cyber-layer detector: C_t = [D_t, L_t, R_t, A_t, Q_t] per device over a trailing window (spec Section 7.2)."""
import numpy as np
import pandas as pd
from scipy.stats import binom, norm

# Ratios are exact with zero guards: an epsilon in the denominator would push e.g. 1 drop in 5 past a 0.2 threshold.
EPS_NUM = 1e-9
COMPONENT_EVENT = {"D": "packet_drop_spike", "L": "latency_spike", "R": "replay_suspected",
                   "A": "unauth_command", "Q": "sequence_timestamp_anomaly"}


def cyber_features(packets: pd.DataFrame, devices: list[str], times: np.ndarray, step: float,
                   cfg: dict) -> pd.DataFrame:
    """C_t for every (device, evaluation time). Window = (t - W, t] on sample_time."""
    W = cfg["window_seconds"]
    base, lmax = cfg["latency_baseline_ms"] / 1000.0, cfg["latency_max_ms"] / 1000.0
    tol = cfg["timestamp_tolerance_ms"] / 1000.0
    tel = packets[packets.msg_type == "telemetry"].sort_values(["src", "sample_time"])
    cmd = packets[packets.msg_type == "command"]

    # Per-packet anomaly flags, computed once in arrival order per device.
    tel = tel.assign(
        latency=tel.arrival_time - tel.sample_time,
        seq_bad=tel.groupby("src").seq.diff().fillna(1) <= 0,
        ts_bad=(tel.groupby("src").device_timestamp.diff().fillna(step) <= 0)
        | ((tel.device_timestamp - tel.sample_time).abs() > tol),
        dup=tel.duplicated(["src", "payload_hash"], keep="first"),
    )
    by_dev = {d: g for d, g in tel.groupby("src")}
    cmd_by_dev = {d: g for d, g in cmd.groupby("dst")}
    expected = int(round(W / step))
    t_eval = np.asarray([t for t in times if t + step >= W], dtype=float)   # full windows only

    def window_sums(st: np.ndarray, *cols: np.ndarray):
        """Count and per-column sums over (t - W, t] for every evaluation time (cumulative-sum trick)."""
        order = np.argsort(st, kind="stable")
        st = st[order]
        lo = np.searchsorted(st, t_eval - W, side="right")
        hi = np.searchsorted(st, t_eval, side="right")
        sums = [np.concatenate([[0.0], np.cumsum(c[order].astype(float))]) for c in cols]
        return hi - lo, [s[hi] - s[lo] for s in sums]

    frames = []
    for d in devices:
        g = by_dev.get(d, tel.iloc[0:0])
        c = cmd_by_dev.get(d, cmd.iloc[0:0])
        n, (lat_sum, dup_sum, bad_sum) = window_sums(
            g.sample_time.to_numpy(), g.latency.to_numpy(), g.dup.to_numpy(),
            (g.seq_bad | g.ts_bad).to_numpy())
        n_cmd, (unauth_sum,) = window_sums(c.sample_time.to_numpy(), (~c.authenticated.astype(bool)).to_numpy())
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_lat = np.where(n > 0, lat_sum / n, np.nan)
            frames.append(pd.DataFrame({
                "time": t_eval, "device": d, "n_received": n, "n_expected": expected,
                "mean_latency": mean_lat, "n_commands": n_cmd,
                "D": np.round(np.clip(1 - n / expected, 0, 1), 12) if expected else 0.0,
                "L": np.where(n > 0, np.clip((mean_lat - base) / (lmax - base + EPS_NUM), 0, 1), 0.0),
                "R": np.where(n > 0, np.clip(dup_sum / n, 0, 1), 0.0),
                "A": np.where(n_cmd > 0, unauth_sum / n_cmd, 0.0),
                "Q": np.where(n > 0, np.clip(bad_sum / n, 0, 1), 0.0),
            }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _confidence(comp: str, row, cfg: dict) -> float:
    """Probability that the component's value is not explained by normal operation."""
    if comp == "D":       # binomial tail vs. the nominal loss rate the operator expects
        k = row.n_expected - row.n_received
        return float(binom.cdf(k - 1, row.n_expected, cfg["nominal_loss_rate"]))
    if comp == "L":       # z-test of the window mean latency vs. baseline with nominal jitter
        se = (cfg["nominal_jitter_ms"] / 1000.0) / np.sqrt(max(row.n_received, 1))
        return float(norm.cdf((row.mean_latency - cfg["latency_baseline_ms"] / 1000.0) / se))
    return 1.0            # R, A, Q are deterministic protocol facts, not noisy statistics


def detect_cyber(features: pd.DataFrame, cfg: dict) -> list[dict]:
    """One event at the onset of each exceedance, then at most one every `reemit_seconds` while it lasts."""
    th = cfg["thresholds"]
    reemit = cfg.get("reemit_seconds", 0.0)
    out = []
    last_emit: dict = {}       # (device, component) -> time of last event in the current episode
    if features.empty:
        return out
    for row in features.sort_values(["device", "time"]).itertuples():
        for comp, event_type in COMPONENT_EVENT.items():
            value = getattr(row, comp)
            key = (row.device, comp)
            if value <= th[comp]:
                last_emit.pop(key, None)          # episode over
                continue
            if key in last_emit and row.time - last_emit[key] < reemit:
                continue
            last_emit[key] = row.time
            out.append({
                    "event_time": row.time, "arrival_time": row.time, "event_type": event_type,
                    "asset_id": row.device, "observed_value": value, "expected_value": 0.0,
                    "anomaly_score": value, "confidence": _confidence(comp, row, cfg),
                    "detail": {"component": comp, "D": row.D, "L": row.L, "R": row.R, "A": row.A, "Q": row.Q},
                })
    return out
