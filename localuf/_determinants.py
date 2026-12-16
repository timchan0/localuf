from localuf.type_aliases import Node


class Determinant:
    """Base class for determining whether a node is a boundary."""

    def __init__(self, d: int, long_axis: int) -> None:
        self._D = d
        self._LONG_AXIS = long_axis

    @property
    def D(self):
        """Code distance."""
        return self._D

    @property
    def LONG_AXIS(self):
        """Axis along which node coordinates run from -1 to d-1 inclusive."""
        return self._LONG_AXIS

    def is_boundary(self, v: Node):
        """See ``_base_classes.Code.is_boundary``."""
        # `node` either (i, j) or (j, t) or (i, j, t).
        return v[self.LONG_AXIS] in {-1, self.D-1}


class SpaceDeterminant(Determinant):
    """Determines only space boundaries.
    
    Extends ``Determinant``.
    """


class SpaceTimeDeterminant(Determinant):
    """Determines space and time boundaries.
    
    Extends ``Determinant``.
    
    Overriden methods:
    
    * ``__init__``
    * ``is_boundary``
    """

    def __init__(
            self,
            d: int,
            long_axis: int,
            time_axis: int,
            window_height: int
    ):
        super().__init__(d, long_axis)
        self._TIME_AXIS = time_axis
        self._WINDOW_HEIGHT = window_height

    @property
    def TIME_AXIS(self):
        """Axis representing time."""
        return self._TIME_AXIS
    
    @property
    def WINDOW_HEIGHT(self):
        """Total height of the sliding window."""
        return self._WINDOW_HEIGHT

    def is_boundary(self, v: Node):
        is_space_boundary = super().is_boundary(v)
        is_time_boundary = v[self.TIME_AXIS]==self.WINDOW_HEIGHT
        return is_space_boundary or is_time_boundary
