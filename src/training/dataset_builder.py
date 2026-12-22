"""Batch scenario orchestrator: samples labeled scenarios across the five dataset families (spec Section 10).

Each run is written as
  <out>/<batch>/<run_id>/observed/        observed_telemetry.parquet, packets.parquet   (detector-visible)
  <out>/<batch>/<run_id>/ground_truth/    ground_truth.parquet, attack_truth.parquet, labels.json
and every run's labels are collected in data/processed/<batch>/labels.parquet with a grouped split.
"""
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pandapower as pp

from src.simulation.disturbance import build_timeline, downstream_buses
from src.simulation.load_profiles import make_profile
from src.simulation.scenario import load_config, run_scenario
from src.topology.asset_mapping import DeviceMap, branch_to_pp
from src.topology.ieee33 import feeder_graph, load_network

RADIAL = [f"BRANCH-{k}" for k in range(2, 33)]     # BRANCH-1 is the substation exit
TIES = [f"BRANCH-{k}" for k in range(33, 38)]
LOAD_BUSES = [f"BUS-{n}" for n in range(2, 34)]
SUBTYPES = {
    "normal": ["NONE"],
    "benign_disturbance": ["LOAD_STEP", "LOAD_RAMP", "RECONFIGURATION", "COMM_DEGRADATION"],
    "physical_fault": ["BRANCH_FAULT"],
    "cyber_attack": ["FDI", "DOS", "REPLAY", "CONTROL_INJECTION"],
    "coordinated": ["CI_REPLAY", "CI_FDI", "FAULT_DOS", "MULTI_FDI"],
}


class ScenarioSampler:
    def __init__(self, ds_cfg: dict):
        self.net = load_network()
        self.dmap = DeviceMap(self.net)
        self.feeder = feeder_graph(self.net)
        self.onset = ds_cfg["timing"]["onset_seconds"]
        self.dur = ds_cfg["timing"]["attack_duration_seconds"]
        self.v_min = float(ds_cfg["switching"]["min_voltage_pu"])
        self.check_scale = float(ds_cfg["switching"]["check_load_scale"])
        self._vmin_cache: dict = {}
        # Optional harder settings. Without this section every draw is identical to the pilot dataset.
        self.hard = ds_cfg.get("challenge") or {}
        self.start = None        # onset drawn for the latest sample

    # ---------- helpers ----------
    def _window(self, rng):
        start = float(rng.integers(self.onset[0], self.onset[1] + 1))
        self.start = start
        return start, float(rng.integers(self.dur[0], self.dur[1] + 1))

    def _range(self, key: str, default: tuple) -> tuple:
        return tuple(self.hard.get(key, default))

    def _injection(self, rng, branch, t) -> dict:
        a = {"type": "CONTROL_INJECTION", "target_branch": branch, "action": "open", "time": t}
        if self.hard and rng.random() < self.hard["forged_relay_probability"]:
            a["forge_relay"] = True
            a["forge_pickup"] = bool(rng.random() < 0.5)
        return a

    def _congestion(self, rng, start, dur) -> dict:
        """Benign congestion anywhere: the whole network, one RTU section, or a few neighbouring devices."""
        where = rng.integers(3)
        rtu = str(rng.choice(sorted(set(self.dmap.bus_rtu.values()))))
        devices = (None if where == 0 else [self.dmap.bus_ied[b] for b, r in self.dmap.bus_rtu.items()
                                            if r == rtu and b in self.dmap.bus_ied] if where == 1 else self._ieds_near(rng))
        return {"type": "COMM_DEGRADATION", "start": start, "duration": dur, "devices": devices,
                "loss_rate": float(rng.uniform(*self._range("congestion_loss", (0.01, 0.05)))),
                "extra_latency_ms": float(rng.uniform(*self._range("congestion_latency_ms", (40, 190)))),
                "extra_jitter_ms": float(rng.uniform(2, 20))}

    def _reconfiguration(self, rng, start) -> dict:
        """Make-before-break: close a tie, then open a branch on the loop it forms."""
        tie = str(rng.choice(TIES))
        path = nx.shortest_path(self.feeder, *self.dmap.branch_buses[tie])
        loop = [self.feeder.edges[u, v]["branch_id"] for u, v in zip(path, path[1:])]
        loop = [br for br in loop if self._switching_ok(br, tie)]
        return {"type": "SWITCHING", "commands": [{"time": start + 0.2, "target": tie, "action": "close"},
                                                  {"time": start + 2.2, "target": str(rng.choice(loop)), "action": "open"}]}

    def background(self, rng) -> list[dict]:
        """An unrelated benign event near the onset, at a random place. It never changes the label."""
        if not self.hard or rng.random() >= self.hard["background_probability"]:
            return []
        t = self.start + float(rng.uniform(-1, 1)) * self.hard["background_offset_seconds"]
        kind = ("LOAD", "CONGESTION", "SWITCHING")[rng.integers(3)]
        if kind == "LOAD":
            buses = None if rng.random() < 0.5 else list(map(str, rng.choice(LOAD_BUSES, int(rng.integers(1, 4)), replace=False)))
            return [{"type": "LOAD_CHANGE", "start": t, "magnitude": float(rng.uniform(-0.15, 0.15)), "buses": buses}]
        if kind == "CONGESTION":
            return [self._congestion(rng, t, float(rng.integers(self.dur[0], self.dur[1] + 1)))]
        return [self._reconfiguration(rng, t)]

    def solvable(self, actions: list[dict], profile, duration: float) -> bool:
        """Every grid state solves, no unfaulted state is below 0.80 p.u., and authorized switching alone never
        cuts off supply (only a fault or an injected command may)."""
        outage_expected = any(a["type"] in ("BRANCH_FAULT", "CONTROL_INJECTION") for a in actions)
        tl = build_timeline(actions, None, self.net, self.dmap, profile)
        net = copy.deepcopy(self.net)
        p0, q0 = net.load.p_mw.to_numpy(), net.load.q_mvar.to_numpy()
        for s in {tl.state_at(float(t)) for t in np.arange(0.0, duration)}:
            k = np.array(s.load_scale)
            net.load["p_mw"], net.load["q_mvar"] = p0 * k, q0 * k
            net.line["in_service"] = list(s.line_closed)
            net.shunt.drop(net.shunt.index, inplace=True)
            for bus, p, q in s.shunts:
                pp.create_shunt(net, bus, p_mw=p, q_mvar=q)
            try:
                pp.runpp(net, numba=False)
            except pp.LoadflowNotConverged:
                return False
            if not s.shunts and net.res_bus.vm_pu.min() < 0.80:
                return False
            if not outage_expected and net.res_bus.vm_pu.isna().any():
                return False
        return True

    def _ieds_near(self, rng, k_max=3):
        bus = str(rng.choice(LOAD_BUSES))
        near = sorted(nx.single_source_shortest_path_length(self.feeder, bus, cutoff=1), key=lambda b: b != bus)
        k = int(rng.integers(1, k_max + 1))
        return [self.dmap.bus_ied[b] for b in near[:k] if b in self.dmap.bus_ied]

    def _fdi(self, rng, start, dur, bus=None):
        return {"type": "FDI", "target_bus": bus or str(rng.choice(LOAD_BUSES)), "start_time": start,
                "duration": dur, "intensity": str(rng.choice(["low", "medium", "high"], p=[0.25, 0.5, 0.25])),
                "mode": str(rng.choice(["relative", "additive", "ramp"], p=[0.6, 0.2, 0.2])),
                "direction": int(rng.choice([1, -1]))}

    def _switching_ok(self, opened: str, closed: str) -> bool:
        """Operators only switch when the result is acceptable: every bus supplied, at an adequate voltage,
        at the heaviest loading any run uses."""
        key = (opened, closed)
        if key not in self._vmin_cache:
            net = copy.deepcopy(self.net)
            net.load.scaling = self.check_scale
            net.line.loc[branch_to_pp(opened), "in_service"] = False
            net.line.loc[branch_to_pp(closed), "in_service"] = True
            try:
                pp.runpp(net, numba=False)
                self._vmin_cache[key] = float(net.res_bus.vm_pu.fillna(0.0).min())
            except pp.LoadflowNotConverged:
                self._vmin_cache[key] = 0.0
        return self._vmin_cache[key] >= self.v_min

    def _restoring_tie(self, rng, branch):
        dead = set(downstream_buses(self.net, self.dmap, branch))
        ok = [t for t in TIES if len(dead & set(self.dmap.branch_buses[t])) == 1 and self._switching_ok(branch, t)]
        return str(rng.choice(ok)) if ok else None

    def _fault(self, rng, start):
        br = str(rng.choice(RADIAL))
        a = {"type": "BRANCH_FAULT", "branch": br, "time": start - 0.5 + float(rng.uniform(0, 0.4)),
             "protection_delay_s": float(rng.uniform(0.8, 1.5)), "fault_p_mw": float(rng.uniform(0.5, 3.0)),
             "fault_q_mvar": float(rng.uniform(1.0, 5.0))}
        tie = self._restoring_tie(rng, br)
        if tie and rng.random() < 0.5:
            a["restore"] = {"tie": tie, "delay_s": float(rng.uniform(5, 30))}
        if self.hard:
            lost = self.hard["relay_message_loss"]
            a["report_pickup"], a["report_trip"] = bool(rng.random() >= lost), bool(rng.random() >= lost)
        return a

    # ---------- sampling ----------
    def sample(self, family: str, subtype: str, rng) -> tuple[list[dict], dict]:
        """Return (actions, label) for one run."""
        start, dur = self._window(rng)
        lab = {"incident_class": "BENIGN", "attack_type": "NONE", "affected_bus_ids": [], "affected_branch_ids": [],
               "onset_time": None, "end_time": None}
        acts: list[dict] = []
        d = self.dmap
        if subtype == "LOAD_STEP":
            buses = None if rng.random() < 0.5 else list(rng.choice(LOAD_BUSES, int(rng.integers(1, 4)), replace=False))
            acts = [{"type": "LOAD_CHANGE", "start": start, "magnitude": float(rng.uniform(-0.15, 0.15)), "buses": buses}]
        elif subtype == "LOAD_RAMP":
            acts = [{"type": "LOAD_CHANGE", "start": start, "magnitude": float(rng.uniform(-0.15, 0.15)),
                     "ramp_seconds": dur, "buses": None}]
        elif subtype == "RECONFIGURATION":      # make-before-break: close a tie, open a branch on its loop
            tie = str(rng.choice(TIES))
            a, b = d.branch_buses[tie]
            path = nx.shortest_path(self.feeder, a, b)
            loop = [self.feeder.edges[u, v]["branch_id"] for u, v in zip(path, path[1:])]
            loop = [br for br in loop if self._switching_ok(br, tie)]
            acts = [{"type": "SWITCHING", "commands": [{"time": start + 0.2, "target": tie, "action": "close"},
                                                       {"time": start + 2.2, "target": str(rng.choice(loop)),
                                                        "action": "open"}]}]
        elif subtype == "COMM_DEGRADATION" and self.hard:
            acts = [self._congestion(rng, start, dur)]
        elif subtype == "COMM_DEGRADATION":
            acts = [{"type": "COMM_DEGRADATION", "start": start, "duration": dur,
                     "loss_rate": float(rng.uniform(0.01, 0.05)), "extra_latency_ms": float(rng.uniform(40, 190)),
                     "extra_jitter_ms": float(rng.uniform(2, 20)),
                     "devices": None if rng.random() < 0.5 else self._ieds_near(rng)}]
        elif subtype == "BRANCH_FAULT":
            f = self._fault(rng, start)
            acts = [f]
            lab.update(incident_class="PHYSICAL_FAULT", affected_branch_ids=[f["branch"]],
                       affected_bus_ids=[d.branch_buses[f["branch"]][1]], onset_time=f["time"],
                       end_time=f["time"] + f["protection_delay_s"])
        elif subtype == "FDI":
            f = self._fdi(rng, start, dur)
            acts = [f]
            lab.update(incident_class="CYBER_ATTACK", attack_type="FDI", affected_bus_ids=[f["target_bus"]],
                       onset_time=start, end_time=start + dur)
        elif subtype == "DOS":
            targets = self._ieds_near(rng)
            acts = [{"type": "DOS", "targets": targets, "start": start, "duration": dur,
                     "loss_rate": float(rng.uniform(*self._range("dos_loss", (0.6, 0.95)))),
                     "extra_latency_ms": float(rng.uniform(*self._range("dos_latency_ms", (80, 300))))}]
            lab.update(incident_class="CYBER_ATTACK", attack_type="DOS",
                       affected_bus_ids=[d.ied_bus[t] for t in targets], onset_time=start, end_time=start + dur)
        elif subtype == "REPLAY":
            targets = self._ieds_near(rng)
            acts = [{"type": "REPLAY", "targets": targets, "start": start, "duration": dur,
                     "record_offset_s": float(min(start, dur + rng.integers(0, 20)))}]
            if acts[0]["record_offset_s"] < dur:          # not enough history: shorten the replay
                acts[0]["duration"] = dur = acts[0]["record_offset_s"]
            lab.update(incident_class="CYBER_ATTACK", attack_type="REPLAY",
                       affected_bus_ids=[d.ied_bus[t] for t in targets], onset_time=start, end_time=start + dur)
        elif subtype == "CONTROL_INJECTION":
            br = str(rng.choice(RADIAL))
            acts = [self._injection(rng, br, start + 0.3)]
            lab.update(incident_class="CYBER_ATTACK", attack_type="CONTROL_INJECTION", affected_branch_ids=[br],
                       affected_bus_ids=[d.branch_buses[br][1]], onset_time=start + 0.3, end_time=None)
        elif subtype in ("CI_REPLAY", "CI_FDI"):
            br = str(rng.choice(RADIAL))
            ci = self._injection(rng, br, start + 0.3)
            dead = downstream_buses(self.net, d, br)
            if subtype == "CI_REPLAY":       # replay the de-energized area's IEDs, including the breaker's own
                targets = sorted({d.bus_ied[b] for b in dead if b in d.bus_ied} | {d.branch_device[br]})
                mask = {"type": "REPLAY", "targets": targets, "start": start, "duration": dur,
                        "record_offset_s": float(min(start, dur + rng.integers(0, 20)))}
                if mask["record_offset_s"] < dur:
                    mask["duration"] = dur = mask["record_offset_s"]
            else:                            # hide the upstream voltage rise at the breaker's from-bus
                up = d.branch_buses[br][0]
                mask = {**self._fdi(rng, start + 1, dur, bus=up if up != "BUS-1" else "BUS-2"),
                        "direction": -1, "intensity": "low", "mode": "relative"}
            acts = [ci, mask]
            lab.update(incident_class="MIXED_CYBER_PHYSICAL", attack_type="MULTI_ATTACK", affected_branch_ids=[br],
                       affected_bus_ids=sorted({d.branch_buses[br][1]} | ({mask["target_bus"]} if "target_bus" in mask else set())),
                       onset_time=start, end_time=start + dur)
        elif subtype == "FAULT_DOS":
            f = self._fault(rng, start)
            relay = d.branch_device[f["branch"]]
            near = [relay] + [d.bus_ied[b] for b in self.feeder.neighbors(d.ied_bus[relay]) if b in d.bus_ied][:2]
            dos = {"type": "DOS", "targets": near, "start": start - 5, "duration": dur + 5,
                   "loss_rate": float(rng.uniform(*self._range("fault_dos_loss", (0.85, 1.0)))),
                   "extra_latency_ms": float(rng.uniform(*self._range("dos_latency_ms", (80, 300))))}
            acts = [f, dos]
            lab.update(incident_class="MIXED_CYBER_PHYSICAL", attack_type="DOS", affected_branch_ids=[f["branch"]],
                       affected_bus_ids=sorted({d.branch_buses[f["branch"]][1]} | {d.ied_bus[t] for t in near}),
                       onset_time=start - 5, end_time=start + dur)
        elif subtype == "MULTI_FDI":
            buses = list(rng.choice(LOAD_BUSES, int(rng.integers(2, 4)), replace=False))
            acts = [self._fdi(rng, start, dur, bus=str(b)) for b in buses]
            lab.update(incident_class="CYBER_ATTACK", attack_type="MULTI_ATTACK", affected_bus_ids=sorted(map(str, buses)),
                       onset_time=start, end_time=start + dur)
        elif subtype != "NONE":
            raise ValueError(subtype)
        return acts, lab


def family_counts(ds_cfg: dict, scale: float) -> dict[str, int]:
    out = {}
    for fam, n in ds_cfg["families"].items():
        k = len(SUBTYPES[fam])
        n = max(k, int(round(n * scale)))
        out[fam] = int(np.ceil(n / k) * k)     # keep subtypes balanced
    return out


def assign_splits(labels: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """Grouped (one campaign = one run), stratified by family/subtype, deterministic."""
    rng = np.random.default_rng(seed)
    split = pd.Series(index=labels.index, dtype=object)
    for _, idx in labels.groupby(["family", "subtype"]).groups.items():
        idx = list(idx)
        rng.shuffle(idx)
        n = len(idx)
        n_val = int(round(n * fractions["validation"]))
        n_test = int(round(n * fractions["test"]))
        n_train = n - n_val - n_test
        if n >= 3 and n_train < 1:
            n_train, n_val = 1, max(0, n_val - 1)
        split[idx[:n_train]] = "train"
        split[idx[n_train:n_train + n_val]] = "validation"
        split[idx[n_train + n_val:]] = "test"
    return split


def _run_one(job: tuple) -> dict:
    """Simulate one planned run and write its files. Deterministic given its seed, so order does not matter."""
    cfg, label, run_dir = job
    res = run_scenario(cfg)
    rd = Path(run_dir)
    (rd / "observed").mkdir(parents=True, exist_ok=True)
    (rd / "ground_truth").mkdir(parents=True, exist_ok=True)
    res.observed_telemetry.to_parquet(rd / "observed" / "observed_telemetry.parquet", index=False)
    res.packets.to_parquet(rd / "observed" / "packets.parquet", index=False)
    res.ground_truth.to_parquet(rd / "ground_truth" / "ground_truth.parquet", index=False)
    res.attack_truth.to_parquet(rd / "ground_truth" / "attack_truth.parquet", index=False)
    (rd / "ground_truth" / "labels.json").write_text(json.dumps({**label, "config": cfg}, indent=2, default=str),
                                                    encoding="utf-8")
    return label


def plan_runs(ds_cfg: dict, batch: str, scale: float) -> list[tuple[dict, dict]]:
    """(scenario config, label) for every run of the batch."""
    base = load_config(ds_cfg["base_config"])
    sampler = ScenarioSampler(ds_cfg)
    plan = []
    for fam, n in family_counts(ds_cfg, scale).items():
        for j in range(n):
            i = len(plan)
            subtype = SUBTYPES[fam][j % len(SUBTYPES[fam])]
            seed = int(ds_cfg["base_seed"]) + i
            rng = np.random.default_rng([seed, 7])
            actions, lab = sampler.sample(fam, subtype, rng)
            cfg = copy.deepcopy(base)
            cfg["attack"] = {"enabled": False}
            cfg["simulation"]["duration_seconds"] = float(ds_cfg["duration_seconds"])
            cfg["experiment"].update(seed=seed, name=batch)
            ops = cfg["operating_conditions"]
            ops.update(load_profile=str(rng.choice(["normal", "peak"], p=[0.8, 0.2])),
                       load_scale_factor=float(rng.uniform(0.9, 1.1)))
            if sampler.hard and subtype != "NONE":       # combined events: redraw until the grid can solve them
                profile = make_profile(ops["load_profile"], ops["load_scale_factor"])
                for _ in range(50):
                    combined = actions + sampler.background(rng)
                    if sampler.solvable(combined, profile, float(ds_cfg["duration_seconds"])):
                        actions = combined
                        break
                    actions, lab = sampler.sample(fam, subtype, rng)
                else:
                    raise RuntimeError(f"no solvable scenario found for run {i} ({subtype})")
            cfg["actions"] = actions
            cfg["communication"]["jitter_ms"] = float(rng.uniform(1, 5))
            run_id = f"run_{i:05d}"
            plan.append((cfg, {"run_id": run_id, "campaign_id": f"{batch}/{run_id}", "family": fam, "subtype": subtype,
                               "seed": seed, **lab, "actions": json.dumps(actions)}))
    return plan


def generate(ds_cfg: dict, batch: str, scale: float, out_root: str = "data/simulated",
             processed_root: str = "data/processed", log=print, workers: int = 1) -> pd.DataFrame:
    t0 = time.time()
    jobs = [(cfg, lab, str(Path(out_root) / batch / lab["run_id"])) for cfg, lab in plan_runs(ds_cfg, batch, scale)]
    rows = []
    if workers > 1:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = "1"              # inherited by workers
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        for lab in (pool.map(_run_one, jobs) if pool else map(_run_one, jobs)):
            rows.append(lab)
            if len(rows) % 50 == 0 or len(rows) == len(jobs):
                log(f"[{len(rows)}/{len(jobs)}] {time.time() - t0:.0f}s")
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    labels = pd.DataFrame(rows)
    labels["split"] = assign_splits(labels, ds_cfg["splits"], int(ds_cfg["base_seed"]))
    pdir = Path(processed_root) / batch
    pdir.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(pdir / "labels.parquet", index=False)
    manifest = {"batch": batch, "scale": scale, "counts": family_counts(ds_cfg, scale), "runs": len(labels),
                "seconds": round(time.time() - t0, 1), "dataset_config": ds_cfg,
                "class_counts": labels.incident_class.value_counts().to_dict(),
                "split_counts": labels.split.value_counts().to_dict()}
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return labels
