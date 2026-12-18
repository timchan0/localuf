"""Top-down growth and merging sweeps with early stopping."""

from __future__ import annotations

from typing import TYPE_CHECKING

from localuf.type_aliases import Node

if TYPE_CHECKING:
    from localuf.decoders.snowflake.main import Snowflake, _Node


class _SheetWindow:
    def __init__(self, decoder: Snowflake):
        self._decoder = decoder
        height = decoder.CODE.SCHEME.WINDOW_HEIGHT
        time_axis = decoder.CODE.TIME_AXIS
        sheets: list[list[_Node]] = [[] for _ in range(height)]
        self._depth: dict[_Node, int] = {}
        for v, node in decoder.NODES.items():
            depth = height - v[time_axis]
            sheets[depth - 1].append(node)
            self._depth[node] = depth
        self._sheets = tuple(tuple(sheet) for sheet in sheets)

    def decode(self, syndrome: set[Node]) -> tuple[int, bool]:
        """Return the number of busy merge passes and whether half merging ran."""
        decoder = self._decoder
        decoder._drop(syndrome)
        active = sum(1 << i for i, sheet in enumerate(self._sheets) if any(node.active for node in sheet))
        if not active and not syndrome:
            return 0, False

        # Incoming defects are not active until the first merging pass.
        syndrome_depth = max((self._depth[decoder.NODES[v]] for v in syndrome), default=0)
        runtime = 0
        unrooted = 0
        ran_half = False
        for whole, grow_node in decoder._SCHEDULE.growth_rounds:
            depth = (active if whole else active | unrooted).bit_length()
            if not whole and depth == 0:
                break
            grew = False
            for sheet in self._sheets[:depth]:
                for node in sheet:
                    grew |= grow_node(node) is not None
            if not whole:
                # Half growth clears unrooted flags even on inactive nodes.
                unrooted = 0
                if not grew and decoder._skip_idle_half:
                    break
                ran_half = True
            steps, active, unrooted = self._merge(whole, active, unrooted, syndrome_depth)
            syndrome_depth = 0
            runtime += steps
        return runtime, ran_half

    def _merge(self, whole: bool, active: int, unrooted: int, syndrome_depth: int = 0) -> tuple[int, int, int]:
        sheets = self._sheets
        height = len(sheets)
        limit = min(max(active.bit_length(), syndrome_depth, 1) + 1, height)
        refreshed = 0
        steps = 0
        while True:
            busy_depth = 0
            depth = 1
            while depth <= limit:
                sheet = sheets[depth - 1]
                if depth > refreshed:
                    for node in sheet:
                        node.update_access()
                    refreshed = depth
                for node in sheet:
                    pushed_to = node.MERGER.merging(whole)
                    if node.busy:
                        busy_depth = depth
                    if pushed_to is not None and self._depth[pushed_to] > limit:
                        limit += 1
                depth += 1

            # Commit together, including any sheet added by a downward push.
            for i, sheet in enumerate(sheets[:limit]):
                sheet_active = sheet_unrooted = False
                for node in sheet:
                    node.update_after_merging()
                    sheet_active |= node.active
                    sheet_unrooted |= node.unrooted
                bit = 1 << i
                active = (active | bit) if sheet_active else (active & ~bit)
                unrooted = (unrooted | bit) if sheet_unrooted else (unrooted & ~bit)
            if busy_depth == 0:
                return steps, active, unrooted
            steps += 1
            limit = min(busy_depth + 1, height)
