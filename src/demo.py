"""`python main.py demo`: simulate one short run per incident type and analyse it with the trained model.

Needs no downloaded data: it uses the scenario template in config/my_fault.yaml and the trained model in
models/challenge_full/. The runs land in data/simulated/custom/demo_*/seed_7, where the dashboard lists them
under Dataset = "My own runs".
"""
import copy
import time
from pathlib import Path

from src.detection.pipeline import _static
from src.incident.analyzer import analyze_run, load_models
from src.simulation.scenario import load_config

TEMPLATE = "config/my_fault.yaml"
OUT = Path("data/simulated/custom")
NAMES = {"BENIGN": "No incident", "PHYSICAL_FAULT": "Physical fault", "CYBER_ATTACK": "Cyberattack",
         "MIXED_CYBER_PHYSICAL": "Cyber-physical"}


def scenarios() -> list[tuple[str, str, str, list[dict]]]:
    """(run name, what happens, expected verdict, actions)."""
    _, dmap = _static()
    relay = dmap.branch_device["BRANCH-8"]
    return [
        ("demo_1_load_change", "All loads +15% over 10 s at 50 s", "BENIGN",
         [{"type": "LOAD_CHANGE", "start": 50.0, "magnitude": 0.15, "ramp_seconds": 10.0, "buses": None}]),
        ("demo_2_fault", "Short circuit on BRANCH-8 at 60 s, relay trips 1 s later", "PHYSICAL_FAULT",
         [{"type": "BRANCH_FAULT", "branch": "BRANCH-8", "time": 60.0, "protection_delay_s": 1.0,
           "fault_p_mw": 2.0, "fault_q_mvar": 4.0, "report_pickup": True, "report_trip": True}]),
        ("demo_3_fdi", "False voltage readings at BUS-18 (high, -6%) from 60 s", "CYBER_ATTACK",
         [{"type": "FDI", "target_bus": "BUS-18", "start_time": 60.0, "duration": 40.0, "intensity": "high",
           "mode": "relative", "direction": -1, "measurement": "vm_pu"}]),
        ("demo_4_replay", "IED-4 replays readings recorded 60 s earlier", "CYBER_ATTACK",
         [{"type": "REPLAY", "targets": ["IED-4"], "start": 70.0, "duration": 60.0, "record_offset_s": 60.0}]),
        ("demo_5_control_injection", "Rogue host opens BRANCH-22 at 70 s", "CYBER_ATTACK",
         [{"type": "CONTROL_INJECTION", "target_branch": "BRANCH-22", "action": "open", "time": 70.0}]),
        ("demo_6_fault_plus_dos", "BRANCH-8 fault at 60 s while its relay is flooded (DoS)", "MIXED_CYBER_PHYSICAL",
         [{"type": "BRANCH_FAULT", "branch": "BRANCH-8", "time": 60.0, "protection_delay_s": 1.0,
           "fault_p_mw": 2.0, "fault_q_mvar": 4.0, "report_pickup": True, "report_trip": True},
          {"type": "DOS", "targets": [relay], "start": 55.0, "duration": 45.0, "loss_rate": 0.9,
           "extra_latency_ms": 200.0}]),
    ]


def run_demo(model_batch: str = "challenge_full") -> list[dict]:
    from main import simulate        # writes observed/ and ground_truth/ exactly like `main.py simulate`
    import yaml

    base = load_config(TEMPLATE)
    limits = base["grid"]["voltage_limits_pu"]
    model, localizer = load_models(model_batch)
    cfg_dir = Path("data/simulated/custom/_configs")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, what, expected, actions in scenarios():
        cfg = copy.deepcopy(base)
        cfg["experiment"]["name"] = name
        cfg["actions"] = actions
        path = cfg_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        t0 = time.perf_counter()
        simulate(str(path), str(OUT), quiet=True)
        run = OUT / name / f"seed_{cfg['experiment']['seed']}"
        A = analyze_run(run, f"{name}_seed_7", model, localizer, limits)
        alerts = [x.record for x in A.incidents if x.record["detection"]["incident_class"] != "BENIGN"]
        best = max(alerts, key=lambda r: r["detection"]["incident_probability"], default=None)
        got = best["detection"]["incident_class"] if best else "BENIGN"
        loc = best["localization"]["affected_buses"] if best else []
        rows.append({"run": f"{name}/seed_7", "scenario": what, "expected": NAMES[expected], "verdict": NAMES[got],
                     "attack_type": best["detection"]["attack_type"] if best else "NONE",
                     "confidence": best["detection"]["calibrated_confidence"] if best else None,
                     "location": loc[0]["bus_id"] if loc else "-", "ok": got == expected,
                     "seconds": round(time.perf_counter() - t0, 1)})
        r = rows[-1]
        conf = f"{r['confidence']:.0%}" if r["confidence"] is not None else "-"
        print(f"{'OK ' if r['ok'] else 'MISS'} {name:<26} expected {r['expected']:<15} got {r['verdict']:<15} "
              f"{conf:>5}  {r['location']:<7} ({r['seconds']} s)", flush=True)
    n = sum(r["ok"] for r in rows)
    print(f"\n{n}/{len(rows)} verdicts as expected. Open the dashboard (python main.py dashboard), "
          "choose Dataset = My own runs, then a demo_* run.")
    return rows
