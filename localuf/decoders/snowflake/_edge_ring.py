"""Circular edge state for the sparse Snowflake window."""

from collections import deque
from collections.abc import Collection
from typing import TYPE_CHECKING

from localuf.type_aliases import Edge

if TYPE_CHECKING:
    from localuf._base_classes import Code
    from localuf._pairs import Pairs


GROWTH_MASK = 0b11
CORRECTION_BIT = 0b100


class _EdgeSheet:
    def __init__(self, width: int):
        self.state = bytearray(width)
        self.corrected: set[int] = set()


class _EdgeRing:
    """Index edges by the time of their earlier endpoint and their floor slot.

    Logical layer zero is the first sheet. Recycling it gives the new top
    layer empty state, including slots for edges that would extend above it.
    """

    def __init__(self, code: 'Code', edges: Collection[Edge]):
        time_axis = code.TIME_AXIS
        self._floor = tuple(edge for edge in edges if min(v[time_axis] for v in edge) == 0)
        self._floor_slots = {edge: i for i, edge in enumerate(self._floor)}
        self._empty_sheet = bytes(len(self._floor))
        self.sheets = deque(_EdgeSheet(len(self._floor)) for _ in range(code.SCHEME.WINDOW_HEIGHT))

    def location(self, code: 'Code', edge: Edge) -> tuple[int, int]:
        layer = min(v[code.TIME_AXIS] for v in edge)
        floor_edge = code.raise_edge(edge, -layer) if layer else edge
        return layer, self._floor_slots[floor_edge]

    def drop(self, pairs: 'Pairs'):
        """Commit the outgoing sheet's corrections and recycle it at the top."""
        floor = self.sheets[0]
        for slot in sorted(floor.corrected):
            pairs.load(self._floor[slot])
        floor.state[:] = self._empty_sheet
        floor.corrected.clear()
        self.sheets.rotate(-1)
