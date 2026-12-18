"""Sparse worklists over Snowflake's fixed decoding graph."""

from __future__ import annotations

from typing import TYPE_CHECKING

from localuf.constants import Growth
from localuf.type_aliases import Node

if TYPE_CHECKING:
    from localuf.decoders.snowflake.main import Snowflake, _Edge, _Node


class _SparseWindow:
    """Track incoming defects and grown edges, retaining tracked nodes until they fall out.

    Track half-grown edges for future growth. Add their endpoints to the node
    worklist when the edges become fully grown and can carry defects.
    Nodes outside the node worklist are pristine.
    """

    def __init__(self, decoder: Snowflake):
        self._decoder = decoder
        code = decoder.CODE
        time_axis = code.TIME_AXIS
        nodes, edges = decoder.NODES, decoder.EDGES
        self._node_below = {
            node: nodes[code.raise_node(v, -1)] for v, node in nodes.items() if v[time_axis] > 0
        }
        self._edge_below = {
            edge: edges[code.raise_edge(e, -1)]
            for e, edge in edges.items() if all(v[time_axis] > 0 for v in e)
        }
        self._node_order = {node: i for i, node in enumerate(nodes.values())}
        self._floor_order = {
            edge: i for i, edge in enumerate(edges.values()) if edge not in self._edge_below
        }
        self.reset()

    def reset(self):
        self._nodes: set[_Node] = set()
        self._edges: set[_Edge] = set()

    def decode(self, syndrome: set[Node]) -> tuple[int, bool]:
        """Return the number of busy merge passes and whether half merging ran."""
        if not self._nodes and not self._edges and not syndrome:
            return 0, False
        self._drop_edges()
        self._drop_nodes(syndrome)
        if not self._nodes:
            return 0, False

        decoder = self._decoder
        nodes = sorted(self._nodes, key=self._node_order.__getitem__)
        runtime = 0
        ran_half = False
        for whole, grow_node in decoder._SCHEDULE.growth_rounds:
            grew = False
            for node in nodes:
                changed_edges = grow_node(node)
                # An eligible node toggles its whole flag even if every incident edge is full.
                grew |= changed_edges is not None
                if changed_edges:
                    for e in changed_edges:
                        edge = decoder.EDGES[e]
                        self._edges.add(edge)
                        if edge.growth is Growth.FULL:
                            self._nodes.add(decoder.NODES[e[0]])
                            self._nodes.add(decoder.NODES[e[1]])
            if not whole:
                if not grew and decoder._skip_idle_half:
                    break
                ran_half = True
            if len(self._nodes) != len(nodes):
                nodes = sorted(self._nodes, key=self._node_order.__getitem__)
            for node in nodes:
                node.update_access()
            while decoder._merge_step(nodes, whole):
                runtime += 1
        return runtime, ran_half

    def _drop_edges(self):
        next_edges: set[_Edge] = set()
        committed: list[_Edge] = []
        for edge in self._edges:
            below = self._edge_below.get(edge)
            if below is not None:
                edge._drop_to(below)
                next_edges.add(below)
            elif edge.correction:
                committed.append(edge)
        for edge in sorted(committed, key=self._floor_order.__getitem__):
            edge.CONTACT.drop()
        for edge in self._edges - next_edges:
            edge.reset()
        for edge in next_edges:
            edge.update_after_drop()
        self._edges = next_edges

    def _drop_nodes(self, syndrome: set[Node]):
        next_nodes: set[_Node] = set()
        for node in self._nodes:
            node._reset_cycle_flags()
            below = self._node_below.get(node)
            if below is not None:
                node._drop_to(below)
                next_nodes.add(below)
        # Clears the old top slots before they receive the incoming syndrome.
        for node in self._nodes - next_nodes:
            node.reset()
        self._decoder._load(syndrome)
        next_nodes.update(self._decoder.NODES[v] for v in syndrome)
        for node in next_nodes:
            node.update_after_drop()
        self._nodes = next_nodes
