"""IEEE 33-bus network loader and feeder topology graph."""
import networkx as nx
import pandapower.networks as pn

from src.topology.asset_mapping import pp_to_bus, pp_to_branch, validate_against_net


def load_network():
    net = pn.case33bw()
    validate_against_net(net)
    return net


def feeder_graph(net) -> nx.Graph:
    """Undirected graph of closed branches, nodes/edges labelled with canonical IDs."""
    g = nx.Graph()
    g.add_nodes_from(pp_to_bus(i) for i in net.bus.index)
    for idx, row in net.line[net.line.in_service].iterrows():
        g.add_edge(pp_to_bus(row.from_bus), pp_to_bus(row.to_bus), branch_id=pp_to_branch(idx))
    return g
