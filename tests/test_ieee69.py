"""The IEEE 69-bus feeder and cross-feeder generalization: the network data is correct, the pipeline runs on it,
and selecting a feeder does not leak into the 33-bus id converters."""
import copy

import numpy as np
import pandapower as pp
import pytest

from src.detection.physical_detector import WLSEstimator
from src.detection.pipeline import load_detector_config, load_threshold, run_detectors
from src.simulation.scenario import load_config, run_scenario
from src.topology.asset_mapping import DeviceMap, active_sizes, bus_to_pp, validate_against_net
from src.topology.ieee33 import load_network
from src.topology.ieee69 import build_ieee69


def test_ieee69_matches_published_base_case():
    net = build_ieee69()
    assert len(net.bus) == 69 and len(net.line) == 68
    pp.runpp(net)
    assert net.load.p_mw.sum() == pytest.approx(3.8021, abs=1e-3)      # Baran & Wu total active load
    assert net.load.q_mvar.sum() == pytest.approx(2.6947, abs=1e-3)
    vmin, vbus = net.res_bus.vm_pu.min(), int(net.res_bus.vm_pu.idxmin())
    assert vmin == pytest.approx(0.9092, abs=1e-3)                     # textbook minimum voltage ...
    assert vbus + 1 == 65                                              # ... at BUS-65
    validate_against_net(net)                                          # radial, single slack, contiguous indices


def test_load_network_sets_active_sizes():
    load_network("ieee69")
    assert active_sizes()["n_bus"] == 69
    assert bus_to_pp("BUS-69") == 68                                   # now a valid id
    load_network("ieee33")
    assert active_sizes()["n_bus"] == 33
    with pytest.raises(ValueError):
        bus_to_pp("BUS-69")                                           # out of range again on the 33-bus feeder


def test_estimator_observable_on_69bus():
    """The 69-bus feeder has zero-injection buses; the estimator must still converge via pseudo-measurements."""
    net = load_network("ieee69")
    det = load_detector_config()
    base = load_config("config/my_fault.yaml")
    base["grid"]["network"] = "ieee69"
    base["actions"] = []
    res = run_scenario(base)
    from src.telemetry.cyber_emulator import received_telemetry
    received = received_telemetry(res.observed_telemetry, res.packets,
                                  DeviceMap(net, "config/asset_mapping_ieee69.yaml"))
    est = WLSEstimator(net, det["physical"]["sensor_sigma"])
    from src.detection.physical_detector import residual_series
    s = residual_series(est, received)
    assert s.converged.mean() > 0.99                                   # converges on essentially every step
    assert np.nanmedian(s.J / s.dof.clip(lower=1)) < 1.5               # and the residual stays near its benign level


def test_frozen_model_classifies_69bus():
    """A fault and an attack on the 69-bus feeder, classified by the 33-bus-trained model, are both caught."""
    model = pytest.importorskip("src.incident.analyzer")
    needs = __import__("pathlib").Path("models/challenge_full/hybrid_model.joblib")
    if not needs.exists():
        pytest.skip("challenge_full model not present")
    from src.evaluation.generalization import run_one
    fault = run_one(("PHYSICAL_FAULT", "fault_BRANCH-30", [
        {"type": "BRANCH_FAULT", "branch": "BRANCH-30", "time": 60.0, "protection_delay_s": 1.0,
         "fault_p_mw": 2.0, "fault_q_mvar": 4.0}], 7))
    fdi = run_one(("CYBER_ATTACK", "fdi_BUS-49", [
        {"type": "FDI", "target_bus": "BUS-49", "start_time": 60.0, "duration": 40.0,
         "intensity": "high", "mode": "relative", "direction": -1}], 7))
    assert fault["predicted_class"] != "BENIGN"                        # the fault is detected (not missed)
    assert fdi["predicted_class"] == "CYBER_ATTACK"                    # the attack is correctly called an attack
