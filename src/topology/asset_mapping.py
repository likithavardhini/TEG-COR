"""Canonical asset IDs <-> pandapower indices.

This is the only module allowed to convert between 1-based IEEE IDs
(BUS-1..BUS-33, BRANCH-1..BRANCH-37) and 0-based pandapower indices.
"""
import re

N_BUSES = 33
N_BRANCHES = 37          # 32 radial branches + 5 normally open tie-lines
N_RADIAL_BRANCHES = 32
SLACK_BUS = "BUS-1"

_BUS_RE = re.compile(r"^BUS-(\d+)$")
_BRANCH_RE = re.compile(r"^BRANCH-(\d+)$")


def _parse(asset_id: str, pattern: re.Pattern, upper: int, kind: str) -> int:
    m = pattern.match(asset_id) if isinstance(asset_id, str) else None
    if not m or not 1 <= int(m.group(1)) <= upper:
        raise ValueError(f"Invalid {kind} id: {asset_id!r} (expected {kind}-1..{kind}-{upper})")
    return int(m.group(1))


def bus_to_pp(bus_id: str) -> int:
    return _parse(bus_id, _BUS_RE, N_BUSES, "BUS") - 1


def pp_to_bus(pp_idx: int) -> str:
    if not 0 <= int(pp_idx) < N_BUSES:
        raise ValueError(f"pandapower bus index out of range: {pp_idx}")
    return f"BUS-{int(pp_idx) + 1}"


def branch_to_pp(branch_id: str) -> int:
    return _parse(branch_id, _BRANCH_RE, N_BRANCHES, "BRANCH") - 1


def pp_to_branch(line_idx: int) -> str:
    if not 0 <= int(line_idx) < N_BRANCHES:
        raise ValueError(f"pandapower line index out of range: {line_idx}")
    return f"BRANCH-{int(line_idx) + 1}"


def all_bus_ids() -> list[str]:
    return [f"BUS-{n}" for n in range(1, N_BUSES + 1)]


def branch_endpoints(net, branch_id: str) -> tuple[str, str]:
    row = net.line.loc[branch_to_pp(branch_id)]
    return pp_to_bus(row.from_bus), pp_to_bus(row.to_bus)


class DeviceMap:
    """IED/RTU <-> BUS/BRANCH resolution from config/asset_mapping.yaml."""

    def __init__(self, net, path: str = "config/asset_mapping.yaml"):
        import yaml
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        lo, hi = cfg["ied"]["buses"]
        self.controller = cfg["controller"]
        self.ied_bus = {cfg["ied"]["pattern"].format(n=n): f"BUS-{n}" for n in range(lo, hi + 1)}
        self.bus_ied = {b: i for i, b in self.ied_bus.items()}
        self.bus_rtu = {f"BUS-{n}": rtu for rtu, buses in cfg["rtu"].items() for n in buses}
        missing = set(all_bus_ids()) - set(self.bus_rtu)
        if missing:
            raise ValueError(f"Buses without an RTU: {sorted(missing)}")
        # Radial branch feeding a bus -> that bus's IED; tie-lines -> RTU of their from-bus.
        self.branch_device = {}
        for idx, row in net.line.iterrows():
            br, to_bus = pp_to_branch(idx), pp_to_bus(row.to_bus)
            if idx < N_RADIAL_BRANCHES:
                self.branch_device[br] = self.bus_ied[to_bus]
            else:
                self.branch_device[br] = self.bus_rtu[pp_to_bus(row.from_bus)]
        self.branch_buses = {pp_to_branch(i): (pp_to_bus(r.from_bus), pp_to_bus(r.to_bus))
                             for i, r in net.line.iterrows()}

    def device_for_bus(self, bus_id: str) -> str:
        return self.bus_ied.get(bus_id) or self.bus_rtu[bus_id]

    def bus_for_device(self, device_id: str) -> str | None:
        return self.ied_bus.get(device_id)

    def rtu_for_device(self, device_id: str) -> str:
        bus = self.ied_bus.get(device_id)
        return self.bus_rtu[bus] if bus else device_id


def validate_against_net(net) -> None:
    """Check the mapping assumptions against a loaded case33bw network."""
    if len(net.bus) != N_BUSES or len(net.line) != N_BRANCHES:
        raise AssertionError(f"Expected {N_BUSES} buses/{N_BRANCHES} lines, got {len(net.bus)}/{len(net.line)}")
    if list(net.bus.index) != list(range(N_BUSES)):
        raise AssertionError("pandapower bus indices are not 0..32")
    if int(net.ext_grid.bus.iloc[0]) != bus_to_pp(SLACK_BUS):
        raise AssertionError("Slack bus is not BUS-1")
    in_service = net.line.in_service.to_numpy()
    if not in_service[:N_RADIAL_BRANCHES].all() or in_service[N_RADIAL_BRANCHES:].any():
        raise AssertionError("Expected BRANCH-1..32 in service and BRANCH-33..37 open")
