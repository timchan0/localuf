"""Sparse worklists over Snowflake's fixed decoding graph."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from localuf.type_aliases import Node

if TYPE_CHECKING:
    from localuf._schemes import Frugal
    from localuf.decoders.snowflake._edge_ring import _EdgeRing
    from localuf.decoders.snowflake.main import Snowflake, _Node


class _SparseWindow:
    """Retain nodes from incoming defects and fully grown edges until they fall out.

    Nodes outside the node worklist are pristine.
    """

    def __init__(self, decoder: Snowflake, edge_ring: _EdgeRing):
        self._decoder = decoder
        self._edge_ring = edge_ring
        code = decoder.CODE
        self._scheme = cast('Frugal', code.SCHEME)
        time_axis = code.TIME_AXIS
        nodes = decoder.NODES
        self._node_below = {
            node: nodes[code.raise_node(v, -1)] for v, node in nodes.items() if v[time_axis] > 0
        }
        self._node_order = {node: i for i, node in enumerate(nodes.values())}
        self.reset()

    def reset(self):
        self._nodes: set[_Node] = set()

    def decode(self, syndrome: set[Node]) -> tuple[int, bool]:
        """Return the number of busy merge passes and whether half merging ran."""
        # A grown edge leaves the window no later than the tracked endpoint that grew it.
        if not self._nodes and not syndrome:
            return 0, False
        self._edge_ring.drop(self._scheme.pairs)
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
                newly_full = grow_node(node)
                # An eligible node toggles its whole flag even if every incident edge is full.
                grew |= newly_full is not None
                if newly_full:
                    for u, v in newly_full:
                        self._nodes.add(decoder.NODES[u])
                        self._nodes.add(decoder.NODES[v])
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
