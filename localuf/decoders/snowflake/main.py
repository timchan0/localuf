import abc
from collections.abc import Callable, Collection, Iterable, Sequence
from collections import defaultdict, Counter
from functools import cache
from typing import Literal, cast

try:
    from typing import override  # py>=3.12
except ImportError:  # pragma: no cover
    from typing_extensions import override

import networkx as nx

from localuf import constants, Repetition, Surface
from localuf.decoders.snowflake._edge_ring import CORRECTION_BIT, GROWTH_MASK, _EdgeRing
from localuf.decoders.snowflake._sheets import _SheetWindow
from localuf.decoders.snowflake._sparse import _SparseWindow
from localuf.decoders.snowflake.constants import RESET, Stage
from localuf.noise import CodeCapacity
from localuf.type_aliases import Edge, Node, Coord, MetricName
from localuf.constants import Growth
from localuf.decoders.policies import DecodeDrawer
from localuf._base_classes import Code
from localuf._schemes import Frugal
from localuf.decoders._base_uf import direction, BaseUF


# Express the rotated graph's displacements as pointer directions. A D still
# denotes a downward pointer even when the edge also spans two spatial sites.
_ROTATED_NEIGHBOR_OFFSETS: dict[direction, tuple[int, int, int]] = {
    'NNU': (-2, 0, 1),
    'NW': (-1, -1, 0),
    'NWU': (-1, -1, 1),
    'NE': (-1, 1, 0),
    'NEU': (-1, 1, 1),
    'W': (0, -1, 0),
    'D': (0, 0, -1),
    'U': (0, 0, 1),
    'E': (0, 1, 0),
    'SWD': (1, -1, -1),
    'SW': (1, -1, 0),
    'SED': (1, 1, -1),
    'SE': (1, 1, 0),
    'SSD': (2, 0, -1),
}


class Snowflake(BaseUF):
    """Snowflake decoder based on UF.
    
    Extends ``BaseUF``.
    Incompatible with code capacity noise model.
    Compatible only with frugal scheme.
    
    Does not use:
    
    * ``_growth`` attribute.
    * ``erasure`` attribute.
    """

    BW_DEFAULT_NODE_SIZE = 360
    """The default node size for black-and-white drawing."""

    def __init__(
            self,
            code: Code,
            merger: Literal['fast', 'slow'] = 'fast',
            schedule: Literal['2:1', '1:1'] = '2:1',
            eager_unroot: bool = False,
            _neighbor_order: Iterable[direction] | None = None,
            _include_timelike_lowest_edges: bool = True,
            *,
            method: Literal['full', 'sheets', 'sparse'] | None = None,
            skip_idle_half: bool = True,
    ):
        """
        :param code: the code to be decoded.
        :param merger: decides whether nodes flood before syncing (fast) or vice versa (slow) in a merging step.
            Setting this to ``'slow'`` helps break down merging for visualisation.
        :param schedule: the cluster growth schedule.
        :param eager_unroot: whether to eagerly unroot nodes.
            If ``True``, unrooting occurs at each broken pointer.
            If ``False``, unrooting occurs only if a defect is about to be pushed along a broken pointer.
        :param _neighbor_order: optionally customizes the order in which each node checks its neighbors.
            For the repetition code, this should be an iterable of the four directions
            ('W', 'E', 'D', 'U') in some order.
            For the unrotated surface code, this should be an iterable of the twelve directions
            ('NWD', 'N', 'NU', 'WD', 'W', 'D', 'U', 'E', 'EU', 'SD', 'S', 'SEU') in some order.
            For the rotated surface code the default is
            ('NNU', 'NW', 'NWU', 'NE', 'NEU', 'W', 'D', 'U', 'E', 'SWD', 'SW', 'SED', 'SE', 'SSD').
            Technically you can exclude the ones which are not part of the decoding the graph
            e.g. the diagonal directions (comprising >=2 characters) for phenomenological noise,
            but if you accidentally exclude a relevant direction
            then no node will ever check that direction for growing, flooding, nor syncing.
            So it is safest to include all twelve directions even if some are not used.
            If ``_neighbor_order`` is not specified, the orders listed above are used.
        :param _include_timelike_lowest_edges: whether to include
            the purely timelike (i.e. 'up') edges in ``self._LOWEST_EDGES``.
        :param method: ``'full'`` sweeps the whole window, ``'sheets'`` uses
            top-down sweeps with early stopping, and ``'sparse'`` tracks touched
            nodes and stores edge state in a circular buffer. The latter two
            require lazy unrooting and support both growth schedules.
            The default selects ``'sparse'`` with lazy unrooting, at least two
            sheets, and no nodes below the floor. Other configurations and
            diagnostic runs use the full window. After diagnostics, reset to
            resume sparse or sheet decoding.
        :param skip_idle_half: in the 2:1 schedule, skip half growth and half
            merging when no node can half-grow. Set to ``False`` to retain
            the original phase sequence for timing and history.

        In a rotated distance-9 Stim benchmark before idle half phases were skipped,
        the full, sheets, and sparse methods took 3.52 s, 1.17 s, and 0.084 s at ``p=1e-4``,
        and 4.17 s, 1.67 s, and 0.424 s at ``p=1e-3``. These were median wall
        times from three runs with 180 requested samples each and graph and
        noise setup completed before timing. Sparse tracking showed the
        largest relative decrease in runtime as the noise level decreased.
        """
        if isinstance(code.NOISE, CodeCapacity):
            raise ValueError('Snowflake incompatible with code capacity noise model.')
        if not isinstance(code.SCHEME, Frugal):
            raise ValueError('Snowflake only compatible with frugal scheme i.e. `code.SCHEME` must be `Frugal`.')
        if method not in (None, 'full', 'sheets', 'sparse'):
            raise ValueError("Snowflake method must be 'full', 'sheets', or 'sparse'.")
        window_height = code.SCHEME.WINDOW_HEIGHT
        time_axis = code.TIME_AXIS
        selected_method = 'sparse' if method is None else method
        if selected_method != 'full':
            requirement = None
            if selected_method == 'sparse' and window_height < 2:
                requirement = 'a window height of at least 2'
            elif eager_unroot:
                requirement = 'lazy unrooting'
            elif any(v[time_axis] < 0 for v in code.NODES):
                requirement = 'a decoding graph with no nodes below the floor'
            if requirement is not None:
                if method is not None:
                    raise ValueError(f"Snowflake method {method!r} requires {requirement}.")
                selected_method = 'full'
        self._method = selected_method
        self._skip_idle_half = skip_idle_half
        self._rotated = isinstance(code, Surface) and code.ROTATED
        super().__init__(code)
        self._SCHEDULE: _Schedule = (_TwoOne if schedule == '2:1' else _OneOne)(self)
        edge_indices = tuple(
            e for e in self.CODE.EDGES
            if all(v[time_axis] < window_height for v in e)
        )
        edge_ring = _EdgeRing(code, edge_indices) if selected_method == 'sparse' else None
        self._edge_ring = edge_ring
        self._EDGES: dict[Edge, _Edge]
        if edge_ring is None:
            self._EDGES = {e: _Edge(self, e) for e in edge_indices}
            node_type = _Node
        else:
            self._EDGES = {e: _RingEdge(self, e, edge_ring) for e in edge_indices}
            node_type = _SparseNode
        if _neighbor_order is None:
            if isinstance(code, Repetition):
                _neighbor_order = ('W', 'E', 'D', 'U')
            elif self._rotated:
                _neighbor_order = _ROTATED_NEIGHBOR_OFFSETS
            else:
                _neighbor_order = ('NWD', 'N', 'NU', 'WD', 'W', 'D', 'U', 'E', 'EU', 'SD', 'S', 'SEU')
        self._NEIGHBOR_ORDER = tuple(_neighbor_order)
        self._NODES = {v: node_type(
            self,
            v,
            merger=merger,
            eager_unroot=eager_unroot,
        ) for v in self.CODE.NODES
        if v[time_axis] < window_height}
        for node in self._NODES.values():
            node._init_adjacency()
        self._DECODE_DRAWER = DecodeDrawer(self._FIG_WIDTH, fig_height=self._FIG_HEIGHT)
        self._stage = Stage.DROP
        """The current stage of the decoder.
        Only used for ``draw_growth`` when ``show_global = True``.
        """
        if self._rotated:
            self._BITSTRING_CONVERTER = _RotatedSurface(code, self.EDGES)
        else:
            self._BITSTRING_CONVERTER = (_Repetition if isinstance(code, Repetition) else _Surface)(code.D, window_height)
        self._LOWEST_EDGES = tuple(self.EDGES[e] for e in self._BITSTRING_CONVERTER.lowest_edges(
            str(code.NOISE),
            _include_timelike_lowest_edges=_include_timelike_lowest_edges,
        ))
        """A tuple of the edges in the bottom layer of the viewing window.
        For repetition code, the edges are ordered
        first by type (up, east)
        then by y-coordinate (west to east).
        For unrotated surface code, the edges are ordered
        first by type (up, south_down, east_up, south_east_up, south, east),
        then by x-coordinate (north to south), then by y-coordinate (west to east).
        For rotated surface code, the edges are ordered lexicographically by endpoints.
        If ``__init__`` was called with ``_include_timelike_lowest_edges = False``,
        the purely timelike (i.e. 'up') edges are excluded.
        """
        self.floor_history: list[str]
        """A list of bitstrings representing
        the correction output from the bottom layer at each drop.
        The order of the bits is given by ``self._LOWEST_EDGES``.
        """
        self.confidence_score_history: defaultdict[
            MetricName, list[float]] = defaultdict(list)
        """A map from metric name to a list of values after each decoding cycle."""
        self.log_active_depth: bool = False
        """Whether to log active depth before each merging pass."""
        self.active_depths: Counter[int] = Counter()
        """Counts by active depth, sampled at the start of each merging pass."""
        self._fast_window: _SparseWindow | _SheetWindow | None = None
        if edge_ring is not None:
            self._fast_window = _SparseWindow(self, edge_ring)
        elif selected_method == 'sheets':
            self._fast_window = _SheetWindow(self)
        self._use_fast_window = self._fast_window is not None
    
    def __repr__(self) -> str:
        return f'decoders.Snowflake({self.CODE})'

    @property
    def method(self) -> Literal['full', 'sheets', 'sparse']:
        """The window traversal selected for ordinary decoding cycles."""
        return self._method

    @property
    def NODES(self):
        """A map from node coordinates to node objects."""
        return self._NODES

    @property
    def EDGES(self):
        """A map from coordinate pairs to edge objects."""
        return self._EDGES

    @property
    def syndrome(self):
        return self.verbose_syndrome.difference(self.CODE.BOUNDARY_NODES)

    @property
    def verbose_syndrome(self):
        return {v for v, node in self.NODES.items() if node.defect}
    
    @property
    def growth(self):
        return {e: edge.growth for e, edge in self.EDGES.items()}

    @property
    def correction(self):
        return {e for e, edge in self.EDGES.items() if edge.correction}

    @cache
    def index_to_id(self, index: Node):
        """Return ID of node at index (j, t) or (i, j, t)."""
        d = self.CODE.D
        h = self.CODE.SCHEME.WINDOW_HEIGHT
        if len(index) == 2:
            j, t = index
            if j == -1:  # on west boundary
                return 2 * (h-1 - t)
            elif j == d-1:  # on east boundary
                return 2 * (h-1 - t) + 1
            else:
                return 2*h + (d-1)*(h-1 - t) + j
        elif self._rotated:
            i, j, t = index
            sites_per_column = (d+1) // 2
            sheet = h-1 - t
            if j == -1:
                return (d+1)*sheet + i//2
            if j == d-1:
                return (d+1)*sheet + sites_per_column + i//2
            return (d+1)*h + sites_per_column*((d-1)*sheet + j) + i//2
        else:  # unrotated surface code
            i, j, t = index
            if j == -1:
                return 2*d * (h-1 - t) + i
            elif j == d-1:
                return 2*d * (h-1 - t) + d + i
            else:
                return 2*d*h + d*(d-1)*(h-1 - t) + d*j + i
            
    def init_history(self):
        """Initialize ``history`` and ``floor_history`` attributes."""
        super().init_history()
        self.floor_history: list[str] = []
        
    @cache
    def id_below(self, id_: int):
        """Return ID of node below node with ID ``id_``.
        
        Answer valid only for nodes not on bottom layer of viewing window.
        In implementation this function would be stored in each node.
        """
        d = self.CODE.D
        h = self.CODE.SCHEME.WINDOW_HEIGHT
        if isinstance(self.CODE, Repetition):
            delta = 2 if id_<2*h else d-1
        elif self._rotated:
            delta = d+1 if id_<(d+1)*h else (d**2-1)//2
        else:  # Surface
            delta = 2*d if id_<2*d*h else d*(d-1)
        return id_ + delta
        
    @override
    def reset(self):
        super().reset()
        for node in self.NODES.values():
            node.reset()
        for edge in self.EDGES.values():
            edge.reset()
        self._stage = Stage.DROP
        try: del self.history
        except AttributeError: pass
        try: del self.floor_history
        except AttributeError: pass
        self.confidence_score_history = defaultdict(list)
        self.log_active_depth = False
        self.active_depths = Counter()
        self._use_fast_window = self._fast_window is not None
        if isinstance(self._fast_window, _SparseWindow):
            self._fast_window.reset()
    
    @override
    def decode(
            self,
            syndrome: set[Node],
            log_history: Literal[False, 'fine', 'coarse'] = False,
            log_floor_history: bool = False,
            metrics: Iterable[MetricName] = (),
            noise_level_for_priors: None | float = None,
            time_only: Literal['all', 'merging', 'unrooting'] = 'merging',
            defects_possible: bool = True,
        ):
        """Perform a decoding cycle i.e. a growth round.
        
        :param syndrome: The syndrome in the new region discovered by the window raise
            i.e. all defects in ``syndrome`` have the time coordinate ``self.CODE.SCHEME.WINDOW_HEIGHT-1``.
        :param log_history: Whether to populate ``history`` attribute;
            'fine' logs each timestep;
            'coarse', only the final timestep of the growth round.
        :param log_floor_history: Whether to populate ``floor_history`` attribute.
        :param metrics: An iterable of metric names to record after the decoding cycle.
            Supported values are 'throughput', 'swim_distance',
            'unclustered_edge_fraction', 'min_defect_height'.
        :param noise_level_for_priors: Noise level to use when computing some DCSs.
        :param time_only: Whether runtime includes a timestep
            for each drop, each grow, and each merging step ('all');
            each merging step only ('merging');
            or each unrooting step only ('unrooting').
        :param defects_possible: Whether to expect there may be defects in the viewing window
            in the current or any future timestep.
            If ``False``, the decoder will perform only 'drop',
            and will skip 'grow' and 'merge' stages.
            This is useful at the end of the memory experiment after the final syndrome data has come in.
        
        :return runtime: Number of timesteps to complete decoding cycle.
            Equals the increase in ``len(self.history)`` if ``log_history == 'fine'`` and ``time_only == 'all'``.
        """
        if (
            self._fast_window is not None and self._use_fast_window and defects_possible
            and time_only == 'merging' and not self.log_active_depth
            and not log_history and not log_floor_history
            and isinstance(metrics, (tuple, list)) and not metrics
        ):
            runtime, ran_half = self._fast_window.decode(syndrome)
            self._stage = (
                self._SCHEDULE.final_stage if ran_half or not self._skip_idle_half
                else Stage.MERGING_WHOLE
            )
            return runtime
        self._stage = Stage.DROP
        if log_floor_history:
            self.floor_history.append(
                ''.join(str(int(e.correction)) for e in self._LOWEST_EDGES))
        self.drop(syndrome)
        if log_history == 'fine': self.append_history()
        runtime = int(time_only == 'all')
        if defects_possible:
            runtime += self._SCHEDULE.finish_decode(
                log_history=log_history,
                time_only=time_only,
            )
        for metric in metrics:
            if metric == 'throughput':
                metric_value = 1/runtime
            elif metric == 'swim_distance':
                metric_value = self.swim_distance(noise_level=noise_level_for_priors)
            elif metric == 'min_defect_height':
                metric_value = self.min_defect_height()
            elif metric == 'unclustered_edge_fraction':
                metric_value = self.unclustered_edge_fraction(noise_level_for_priors)
            else:
                raise ValueError(f'Unknown metric: {metric}.')
            self.confidence_score_history[metric].append(metric_value)
        return runtime
    
    def min_defect_height(self):
        """Calculate the minimum defect height DCS in the current decoding window."""
        return min(
            (coordinate[self.CODE.TIME_AXIS] for coordinate in self.syndrome),
            default=self.CODE.SCHEME.WINDOW_HEIGHT,
        )
    
    def active_depth(self):
        """Calculate the depth of the deepest active sheet in the current decoding window.
        
        Depth here is a positive number and is 0 for no active sheets,
        1 if only the top sheet is active, etc.
        """
        return self.CODE.SCHEME.WINDOW_HEIGHT - min(
            (coordinate[self.CODE.TIME_AXIS] for coordinate, node
            in self.NODES.items() if node.active),
            default=self.CODE.SCHEME.WINDOW_HEIGHT,
        )
    
    def drop(self, syndrome: set[Node]):
        """Make all nodes perform a ``drop`` i.e. raise window by a layer."""
        self._use_fast_window = False
        self._drop(syndrome)

    def _drop(self, syndrome: set[Node]):
        # SLIDE EDGES DOWN
        for edge in self.EDGES.values():
            edge.CONTACT.drop()
        for edge in self.EDGES.values():
            edge.update_after_drop()
        # SLIDE NODES DOWN
        for node in self.NODES.values():
            node.FRIENDSHIP.drop()
        self._load(syndrome)
        for node in self.NODES.values():
            node.update_after_drop()

    def _load(self, syndrome: set[Node]):
        """Load ``syndrome`` onto decoder.
        
        I.e. top sheet inherits the new measurement round results.
        Note do not set ``active`` as ``defect``
        else nodes in top sheet of viewing window will grow.
        This growth would be premature as there are no edges above these nodes,
        leading to uneven cluster shapes.
        """
        for v in syndrome:
            self.NODES[v].next_defect ^= True

    def merge(
        self,
        whole: bool,
        log_history: Literal[False, 'fine', 'coarse'],
        time_only: Literal['all', 'merging', 'unrooting'] = 'merging',
    ):
        """Make all nodes perform ``merging`` until none are busy.
        
        Emergent effect: merge touching clusters, push defects to roots.

        When logging active depth, sample before each pass, including the pass
        that finds no busy nodes and ends the loop.
        
        :param whole: whether to perform ``MERGING_WHOLE`` or ``MERGING_HALF`` stage.
        :param log_history: as in ``decode`` inputs.
        :param time_only: as in ``decode`` inputs.
        
        :return runtime: Number of merging timesteps counted.
        """
        self._use_fast_window = False
        runtime = 0
        nodes = self.NODES.values()
        while True:
            if self.log_active_depth:
                self.active_depths[self.active_depth()] += 1
            busy = self._merge_step(nodes, whole)
            runtime += any(node.cid == RESET for node in nodes) if time_only == 'unrooting' else busy
            if not busy:
                break
            if log_history == 'fine': self.append_history()

        if log_history == 'coarse': self.append_history()
        return runtime

    @staticmethod
    def _merge_step(nodes: Collection['_Node'], whole: bool) -> bool:
        """Run a synchronous merging pass and report whether any node was busy."""
        for node in nodes:
            node.MERGER.merging(whole)
        for node in nodes:
            node.update_after_merging()
        return any(node.busy for node in nodes)

    # DRAWERS

    def _labels(
            self,
            show_global=True,
            show_2_1_schedule_variables=True,
    ):
        """Return the labels dictionary for the drawer.
        
        :param show_global: whether to prepend the global label to the top-left node label.
        :param show_2_1_schedule_variables: whether to show
            node variables specific to the 2:1 cluster growth schedule.
        
        :returns result: A map from node index (as a tuple)
            to the label for the node at that index.
        """
        result = {v: node.label(show_2_1_schedule_variables)
                  for v, node in self.NODES.items()}
        if show_global:
            top_left = min(self.NODES.values(), key=lambda node: node.ID).INDEX
            result[top_left] = str(self._stage) + result[top_left]
        return result

    @override
    def draw_growth(
        self,
        highlighted_edges: set[Edge] | None = None,
        highlighted_edge_color='k',
        unhighlighted_edge_color=constants.DARK_GRAY,
        x_offset=constants.STREAM_X_OFFSET,
        with_labels=True,
        labels: dict[Node, str] | None = None,
        show_global=True,
        show_2_1_schedule_variables: None | bool = None,
        node_size: int | None = None,
        linewidths: float | None = None,
        active_shape='s',
        width: float | None = None,
        arrows: bool | None = None,
        show_boundary_defects=True,
        black_and_white=False,
        # following 2 kwargs are only for `black_and_white = True`
        bw_unhighlighted_width=constants.MEDIUM_THIN,
        bw_unrooted_color=constants.GRAY,
        show_down_pointers_from_bottom=False,
        **kwargs_for_networkx_draw,
    ):
        g = self.CODE.GRAPH
        dig, dig_diedges, dig_edges = self._pointer_digraph(show_down_pointers_from_bottom)
        pos = self.CODE.get_pos(x_offset)
        unrooted_nodes = {v for v, node in self.NODES.items() if node.unrooted}
        if highlighted_edges is None:
            highlighted_edges = self.correction
        if show_2_1_schedule_variables is None:
            show_2_1_schedule_variables = isinstance(self._SCHEDULE, _TwoOne)
        if labels is None:
            labels = self._labels(
                show_global=show_global,
                show_2_1_schedule_variables=show_2_1_schedule_variables,
            )
        if node_size is None:
            node_size = self.BW_DEFAULT_NODE_SIZE if black_and_white else constants.DEFAULT
        if linewidths is None:
            linewidths = constants.THIN if black_and_white else constants.MEDIUM
        if width is None:
            width = constants.WIDE if black_and_white else constants.WIDE_MEDIUM

        if black_and_white:
            return self._draw_growth_black_and_white(
                g, dig, dig_diedges, dig_edges,
                pos, unrooted_nodes,
                highlighted_edges, with_labels, labels,
                node_size=node_size,
                unrooted_color=bw_unrooted_color,
                linewidths=linewidths,
                active_shape=active_shape,
                width=width,
                arrows=arrows,
                unhighlighted_width=bw_unhighlighted_width,
                show_boundary_defects=show_boundary_defects,
                **kwargs_for_networkx_draw,
            )

        # DRAW INACTIVE NODES AND EDGES UNUSED BY POINTERS
        
        # node-related kwargs
        inactive_nodelist = [v for v, node in self.NODES.items() if not node.active]
        inactive_node_color, inactive_edgecolors = self._get_node_color_and_edgecolors(
            outlined_nodes=unrooted_nodes,
            nodelist=inactive_nodelist,
            show_boundary_defects=show_boundary_defects,
        )
        
        # edge-related kwargs
        edgelist = [
            e for e, edge in self.EDGES.items()
            if edge.growth in {Growth.HALF, Growth.FULL}
            and e not in dig_edges
        ]
        edge_color, style = self._get_edge_color_and_style(
            edgelist,
            highlighted_edges,
            highlighted_edge_color,
            unhighlighted_edge_color,
        )
        nx.draw(
            g,
            pos=pos,
            with_labels=with_labels,
            labels=labels,
            nodelist=inactive_nodelist,
            node_size=node_size,
            node_color=inactive_node_color,
            linewidths=linewidths,
            edgecolors=inactive_edgecolors,
            edgelist=edgelist,
            width=width,
            edge_color=edge_color,
            style=style,
            **kwargs_for_networkx_draw,
        )

        # DRAW ACTIVE NODES
        active_nodelist = [v for v, node in self.NODES.items() if node.active]
        active_node_color, active_edgecolors = self._get_node_color_and_edgecolors(
            outlined_nodes=unrooted_nodes,
            nodelist=active_nodelist,
            show_boundary_defects=show_boundary_defects,
        )
        # need not actually pass `show_boundary_defects`
        # as boundary nodes are never active
        # but include in case need test correctness
        nx.draw_networkx_nodes(
            g,
            pos,
            nodelist=active_nodelist,
            node_size=node_size,
            node_color=active_node_color, # type: ignore
            node_shape=active_shape,
            linewidths=linewidths,
            edgecolors=active_edgecolors,
        )

        # DRAW EDGES USED BY POINTERS
        dig_edge_color = [
            highlighted_edge_color if e in highlighted_edges else
            unhighlighted_edge_color for e in dig_edges
        ]
        nx.draw_networkx_edges(
            dig,
            pos,
            node_size=node_size,
            edgelist=dig_diedges,
            width=width,
            edge_color=dig_edge_color, # type: ignore
            arrows=arrows,
        )

    def _draw_growth_black_and_white(
        self,
        g: nx.Graph, dig: nx.DiGraph, dig_diedges: list[Edge], dig_edges: list[Edge],
        pos: dict[Node, Coord], unrooted_nodes: set[Node],
        highlighted_edges: set[Edge], with_labels: bool, labels: dict[Node, str],
        node_size=BW_DEFAULT_NODE_SIZE,
        unrooted_color=constants.GRAY,
        linewidths=constants.THIN,
        active_shape='s',
        width=constants.WIDE,
        unhighlighted_width=constants.MEDIUM_THIN,
        arrows: bool | None = None,
        show_boundary_defects=True,
        **kwargs_for_networkx_draw,
    ):

        # DRAW INACTIVE DETECTORS AND EDGES UNUSED BY POINTERS
        
        # node-related kwargs
        inactive_detector_list = [v for v, node in self.NODES.items() if not (node.active or node._IS_BOUNDARY)]
        inactive_detector_linewidths = [width if v in self.verbose_syndrome else linewidths for v in inactive_detector_list]
        inactive_detector_color = [unrooted_color if v in unrooted_nodes else 'w' for v in inactive_detector_list]
        
        # edge-related kwargs
        edgelist = [
            e for e, edge in self.EDGES.items()
            if edge.growth in {Growth.HALF, Growth.FULL}
            and e not in dig_edges
        ]
        edge_width = [
            width if e in highlighted_edges else
            unhighlighted_width for e in edgelist
        ]
        style = [
            ':' if self.growth[e] is Growth.HALF else
            '-' for e in edgelist
        ]
        nx.draw(
            g,
            pos=pos,
            with_labels=with_labels,
            labels=labels,
            nodelist=inactive_detector_list,
            node_size=node_size,
            node_color=inactive_detector_color,
            linewidths=inactive_detector_linewidths,
            edgecolors='k',
            edgelist=edgelist,
            width=edge_width,
            edge_color='k',
            style=style,
            **kwargs_for_networkx_draw,
        )

        # DRAW ACTIVE DETECTORS
        active_detector_list = [v for v, node in self.NODES.items() if node.active]
        active_detector_linewidths = [width if v in self.verbose_syndrome else linewidths for v in active_detector_list]
        active_detector_color = [unrooted_color if v in unrooted_nodes else 'w' for v in active_detector_list]
        nx.draw_networkx_nodes(
            g,
            pos,
            nodelist=active_detector_list,
            node_size=node_size,
            node_color=active_detector_color, # type: ignore
            node_shape=active_shape,
            linewidths=active_detector_linewidths,
            edgecolors='k',
        )

        # DRAW BOUNDARY NODES
        boundary_nodelist = [v for v, node in self.NODES.items() if node._IS_BOUNDARY]
        boundary_linewidths = [width if v in self.verbose_syndrome else linewidths for v in boundary_nodelist] \
            if show_boundary_defects else linewidths
        nx.draw_networkx_nodes(
            g,
            pos,
            nodelist=boundary_nodelist,
            node_size=node_size,
            node_color='w',
            node_shape='8',
            linewidths=boundary_linewidths,
            edgecolors='k',
        )

        # DRAW EDGES USED BY POINTERS
        dig_edge_width = [
            width if e in highlighted_edges else
            unhighlighted_width for e in dig_edges
        ]
        nx.draw_networkx_edges(
            dig,
            pos,
            node_size=node_size,
            edgelist=dig_diedges,
            width=dig_edge_width, # type: ignore
            edge_color='k',
            arrows=arrows,
        )

    def _pointer_digraph(self, show_down_pointers_from_bottom=False):
        """
        :param show_down_pointers_from_bottom: Whether to show downward pointers
            from nodes in the bottom sheet of the viewing window.

        :return dig: A NetworkX digraph representing the fully grown edges used by pointers.
        :return dig_diedges: The set of the digraph's edges as directed edges.
        :return dig_edges: The set of the digraph's edges as undirected edges.
        """
        # TODO: this is a temporary fix of ``_DigraphMaker.pointer_digraph``.
        # i.e. ``self.__init__`` used to have the line
        # ``self._DIGRAPH_MAKER = DigraphMaker(self.NODES, self.growth)``.
        dig = nx.DiGraph()
        dig.add_nodes_from(self.NODES.keys())
        dig_diedges: list[Edge] = []
        dig_edges: list[Edge] = []
        for u, node in self.NODES.items():
            if node.pointer != 'C':
                try:
                    e, index = node.NEIGHBORS[node.pointer]
                    if self.EDGES[e].growth is Growth.FULL:
                        v = e[index]
                        dig.add_edge(u, v)
                        dig_diedges.append((u, v))
                        dig_edges.append(e)
                except KeyError:  # node in bottom sheet points down
                    if show_down_pointers_from_bottom:
                        provisional_neighbors = node.get_provisional_neighbors(self, u)
                        e, index = provisional_neighbors[node.pointer]
                        v = e[index]
                        dig.add_edge(u, v)
                        dig_diedges.append((u, v))
                        dig_edges.append(e)
        return dig, dig_diedges, dig_edges
    
    @override
    def draw_decode(self, **kwargs_for_networkx_draw):
        self._DECODE_DRAWER.draw(self.history, **kwargs_for_networkx_draw)

    @property
    def _FIG_WIDTH(self):
        return max(1, self.CODE.D * self._FIG_FACTOR)
    
    @property
    def _FIG_HEIGHT(self):
        return max(1, (self.CODE.SCHEME.WINDOW_HEIGHT-1) * self._FIG_FACTOR)

    @property
    def _FIG_FACTOR(self):
        n = self.CODE.DIMENSION
        return 3*n*(n-1) / 10
    

    def generate_output(
            self,
            syndromes: list[str] | list[set[Node]],
            output_to_csv_file: str | None = None,
            draw: Literal[False, 'fine', 'coarse'] = False,
            margins=(0.2, 0.2),
            style: Literal['interactive', 'horizontal', 'vertical'] = 'interactive',
            **kwargs_for_draw_decode,
    ):
        """Generate output in the form of bitstrings.
        
        :param syndromes: the input of Snowflake.
            This can either be a list of sets of coordinates (each set representing a syndrome;
            each coordinate specifying a defect), or a list of syndrome vectors (strings of '0's
            and '1's). The vertical (i.e. time) coordinate of each defect must be
            ``self.CODE.SCHEME.WINDOW_HEIGHT-1``.
            
            For syndrome vectors, the ordering of the nodes is:
            - repetition code: west to east.
            - surface code: west to east along each row, then from south to north.
        :param output_to_csv_file: the CSV file path to save the data in e.g. 'snowflake_data.csv'.
            Defaults to ``None``, meaning no CSV file is saved.
        :param draw: whether to skip drawing the decoding process,
            draw it finely or draw it coarsely.
        :param margins: margins for the drawing.
        :param style: how different drawing frames are laid out.
            Can be 'interactive', 'horizontal', or 'vertical'.
        :param kwargs_for_draw_decode: additional keyword arguments for ``decoder.draw_decode()``.
        
        :returns: The output of Snowflake. This is a list of strings, each representing
            the edges in the bottom layer that are flipped just before each drop.
            The ordering of the edges is given by ``self._LOWEST_EDGES``. INCONSISTENCY:
            for the repetition code, the purely timelike edges in the last layer
            are excluded from ``self._LOWEST_EDGES``; the spacelike edges are ordered from west to east.
        
        Side effects:
        
        * If ``output_to_csv_file`` is not None, the input and output of Snowflake
            are saved in a CSV file at path ``output_to_csv_file``.
        * If ``draw`` is True, the decoding process is drawn.
        """
        first_syndrome, *_ = syndromes
        if type(first_syndrome) is str:
            # pad `syndrome_vectors` with zero vectors
            syndrome_vectors: list[str] = syndromes + self.CODE.SCHEME.WINDOW_HEIGHT * ['0'*self._BITSTRING_CONVERTER.LENGTH] # type: ignore
            syndrome_sets = self._BITSTRING_CONVERTER.syndrome_vectors_to_sets(syndrome_vectors)
        else:
            # pad `syndrome_sets` with empty sets
            syndrome_sets: list[set[Node]] = syndromes + self.CODE.SCHEME.WINDOW_HEIGHT * [set()] # type: ignore
            syndrome_vectors = self._BITSTRING_CONVERTER.sets_to_syndrome_vectors(syndrome_sets)
        
        self.init_history()
        for syndrome in syndrome_sets:
            self.decode(syndrome, log_history=draw, log_floor_history=True)
        if draw:
            self.draw_decode(
                margins=margins,
                style=style,
                **kwargs_for_draw_decode,
            )
        if output_to_csv_file is not None:
            import csv
            # Save syndrome vectors and corresponding floor history to CSV
            with open(output_to_csv_file, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                # Write header
                writer.writerow(['syndrome_vector', 'floor_history'])
                # Write data rows
                for syndrome_vector, floor_vector in zip(syndrome_vectors, self.floor_history, strict=True):
                    writer.writerow([syndrome_vector, floor_vector])
        return self.floor_history


class _BitstringConverter(abc.ABC):
    """Converts syndromes from bitstring format to sets of coordinates format."""

    @property
    @abc.abstractmethod
    def LENGTH(self):
        """The expected length of the syndrome vector."""

    def __init__(self, d: int, window_height: int):
        """
        :param d: the code distance.
        :param window_height: the height of the viewing window.
        """
        self._D = d
        self._WINDOW_HEIGHT = window_height

    def syndrome_vectors_to_sets(
            self,
            vectors: Sequence[str],
        ) -> list[set[Node]]:
        """Convert a sequence of syndrome vectors to a list of sets of defects.
        
        
        :param vectors: a sequence of syndrome vectors, each a string of '0's and '1's.
        
        
        :returns: A list of sets of defects, each set corresponding to a syndrome vector.
        """
        return [self._syndrome_vector_to_set(vector) for vector in vectors]

    @abc.abstractmethod
    def _syndrome_vector_to_set(
            self,
            vector: str,
        ) -> set[Node]:
        """Convert a syndrome vector to a set of defects.
        
        The ordering of the nodes is stated in ``Snowflake.generate_output`` docstring.
        """

    def sets_to_syndrome_vectors(
            self,
            syndromes: Sequence[set[Node]],
        ) -> list[str]:
        """Convert a sequence of sets of defects to a list of syndrome vectors.
        
        
        :param syndromes: a sequence of sets of defects.
        
        
        :returns: A list of syndrome vectors, each a string of '0's and '1's, each corresponding to a set of defects.
        """
        return [self._set_to_syndrome_vector(syndrome) for syndrome in syndromes]

    @abc.abstractmethod
    def _set_to_syndrome_vector(
            self,
            syndrome: set[Node],
    ) -> str:
        """Convert a set of defects to a syndrome vector.
        
        The ordering of the nodes is stated in ``Snowflake.generate_output`` docstring.
        """

    @abc.abstractmethod
    def lowest_edges(
            self,
            noise_model: str,
            _include_timelike_lowest_edges: bool = True,
    ) -> tuple[Edge, ...]:
        """Return the edges in the bottom layer of the viewing window
        in the order given by ``Snowflake._LOWEST_EDGES``.
        
        
        :param noise_model: the noise model of the code.
        :param _include_timelike_lowest_edges: whether to include the purely timelike edges.
        """


class _Repetition(_BitstringConverter):

    @property
    def LENGTH(self):
        return self._D - 1
    
    def _syndrome_vector_to_set(self, vector):
        if len(vector) != self.LENGTH:
            raise ValueError(f'Repetition code of distance {self._D} expects syndrome vector of length {self.LENGTH} but received length {len(vector)}.')
        return {(j, self._WINDOW_HEIGHT-1) for j, bit in enumerate(vector) if bit == '1'}
    
    def _set_to_syndrome_vector(self, syndrome):
        ones = {j for j, _ in syndrome}
        return ''.join('1' if j in ones else '0' for j in range(self.LENGTH))
    
    def lowest_edges(self, noise_model, _include_timelike_lowest_edges=True):
        up = tuple(((j, 0), (j, 1)) for j in range(self._D-1)) \
            if _include_timelike_lowest_edges else ()
        east = tuple(((j, 0), (j+1, 0)) for j in range(-1, self._D-1))
        if noise_model == 'phenomenological':
            return up + east
        else:
            raise NotImplementedError(f"Noise model {noise_model} not implemented for repetition code.")


class _Surface(_BitstringConverter):

    @property
    def LENGTH(self):
        return self._D * (self._D - 1)

    def _syndrome_vector_to_set(self, vector):
        if len(vector) != self.LENGTH:
            raise ValueError(f'Surface code of distance {self._D} expects syndrome vector of length {self.LENGTH} but received length {len(vector)}.')
        return {self._bit_position_to_defect(position) for position, bit in enumerate(vector) if bit == '1'}
    
    def _bit_position_to_defect(self, position: int) -> Node:
        """Convert bit position ``position`` to defect coordinate (i, j, t)."""
        return (
            self._D-1 - (position // (self._D-1)),
            position % (self._D-1),
            self._WINDOW_HEIGHT-1,
        )
    
    def _set_to_syndrome_vector(self, syndrome):
        ones = {self._defect_to_bit_position(defect) for defect in syndrome}
        return ''.join('1' if position in ones else '0' for position in range(self.LENGTH))
    
    def _defect_to_bit_position(self, defect: Node) -> int:
        """Convert defect coordinate (i, j, t) to a bit position."""
        i, j, t = defect
        if not (0 <= i < self._D and 0 <= j < self._D-1 and t == self._WINDOW_HEIGHT-1):
            raise ValueError(f'Defect {defect} out of range for surface code of distance {self._D} with window height {self._WINDOW_HEIGHT}.')
        return (self._D-1 - i) * (self._D-1) + j
    
    def lowest_edges(self, noise_model, _include_timelike_lowest_edges=True):
        d = self._D
        up = tuple(
            ((i, j, 0), (i, j, 1)) for i in range(d) for j in range(d-1)) \
            if _include_timelike_lowest_edges else ()
        south_down = tuple(
            ((i, j, 1), (i+1, j, 0)) for i in range(d-1) for j in range(d-1))
        east_up = tuple(
            ((i, j, 0), (i, j+1, 1)) for i in range(d) for j in range(d-2))
        south_east_up = tuple(
            ((i, j, 0), (i+1, j+1, 1)) for i in range(d-1) for j in range(d-2))
        south = tuple(
            ((i, j, 0), (i+1, j, 0)) for i in range(d-1) for j in range(d-1))
        east = tuple(
            ((i, j, 0), (i, j+1, 0)) for i in range(d) for j in range(-1, d-1))
        if noise_model == 'phenomenological':
            return up + south + east
        elif noise_model == 'circuit-level':
            return up + south_down + east_up + south_east_up + south + east
        else:
            raise NotImplementedError(f"Noise model {noise_model} not implemented for surface code.")


class _RotatedSurface(_BitstringConverter):
    def __init__(self, code: Code, edges: Iterable[Edge]):
        h = code.SCHEME.WINDOW_HEIGHT
        super().__init__(code.D, h)
        top_detectors = (v for v in code.DETECTORS if v[-1] == h-1)
        self._detectors = tuple(sorted(top_detectors, key=lambda v: (-v[0], v[1])))
        self._floor_edges = tuple(sorted(e for e in edges if min(e[0][-1], e[1][-1]) == 0))

    @property
    def LENGTH(self):
        return len(self._detectors)

    def _syndrome_vector_to_set(self, vector):
        if len(vector) != self.LENGTH:
            raise ValueError(f'Rotated surface code expects a syndrome vector of length {self.LENGTH}.')
        return {v for v, bit in zip(self._detectors, vector) if bit == '1'}

    def _set_to_syndrome_vector(self, syndrome):
        if syndrome.difference(self._detectors):
            raise ValueError('Rotated surface code syndrome must contain only detectors in the top sheet.')
        return ''.join('1' if v in syndrome else '0' for v in self._detectors)

    def lowest_edges(self, noise_model, _include_timelike_lowest_edges=True):
        if _include_timelike_lowest_edges:
            return self._floor_edges
        return tuple((u, v) for u, v in self._floor_edges if u[:-1] != v[:-1])


class NodeEdgeMixin(abc.ABC):
    """Mixin class for ``_Node`` and ``_Edge``."""

    _SNOWFLAKE: Snowflake

    @property
    def SNOWFLAKE(self):
        """The decoder this node or edge belongs to."""
        return self._SNOWFLAKE


class _Node(NodeEdgeMixin):
    """Node for Snowflake.
    
    Extends ``NodeEdgeMixin``.
    """

    def __init__(
            self,
            snowflake: Snowflake,
            index: Node,
            merger: Literal['fast', 'slow'] = 'fast',
            eager_unroot: bool = False,
        ) -> None:
        """
        :param snowflake: the decoder the node belongs to.
        :param index: index of node.
        :param merger: decides whether to flood before syncing (fast) or vice versa (slow) in a merging step.
        :param eager_unroot: whether to eagerly unroot.
        """
        self._SNOWFLAKE = snowflake
        self._INDEX = index
        self._ID = snowflake.index_to_id(index)
        
        if index[snowflake.CODE.TIME_AXIS] == 0:
            friendship = EagerFriendship if eager_unroot else LazyFriendship
        elif index[snowflake.CODE.TIME_AXIS] == snowflake.CODE.SCHEME.WINDOW_HEIGHT-1:
            friendship = TopSheetFriendship
        else:
            friendship = NodeFriendship
        self._FRIENDSHIP = friendship(self)
        
        provisional_neighbors = self.get_provisional_neighbors(snowflake, index)
        self._NEIGHBORS: dict[direction, tuple[Edge, int]] = {
            pointer: provisional_neighbors[pointer]
            for pointer in snowflake._NEIGHBOR_ORDER
            if provisional_neighbors[pointer][0] in snowflake.EDGES
        }
        self._IS_BOUNDARY = snowflake.CODE.is_boundary(index)
        """Whether this is a boundary node."""
        self.MERGER = _FastMerger(self) if merger == 'fast' else _SlowMerger(self)
        """Provides the node's merging step."""
        self._UNROOTER = _FullUnrooter(self)

        self.active: bool
        """Whether this node belongs to an active cluster.

        See arXiv:2406.01701, Appendix C.1, for the Snowflake node state and its update rules.
        """
        self.whole: bool
        """Whether the node can grow in the whole round of the 2:1 schedule if active."""
        self.cid: int
        """The current cluster ID, or ``RESET`` while unrooting."""
        self.defect: bool
        """Whether a defect is currently present at this node."""
        self.pointer: direction
        """Direction toward the node's parent, or ``'C'`` when it points to itself."""
        self.grown: bool
        """Whether growth in the current decoding cycle has been recorded at this node or relayed to it."""
        self.unrooted: bool
        """Whether the node has been unrooted in the current decoding cycle."""

        self.next_active: bool
        """Provisional active state for the next timestep."""
        self.next_whole: bool
        """Provisional whole-phase flag for the next timestep."""
        self.next_cid: int
        """Provisional cluster ID for the next timestep."""
        self.next_defect: bool
        """Provisional defect state for the next timestep."""
        self.next_pointer: direction
        """Provisional parent pointer for the next timestep."""
        self.next_grown: bool
        """Provisional growth flag for the next timestep."""
        self.next_unrooted: bool
        """Provisional unrooted flag for the next timestep."""

        self.busy: bool
        """Whether the node reports work during the current merging timestep."""
        self.access: dict[direction, _Node]
        """Maps pointer directions to neighbors connected by fully grown edges."""
        self.reset()

    def get_provisional_neighbors(
            self,
            snowflake: Snowflake,
            index: Node,
    ) -> dict[direction, tuple[Edge, int]]:
        if isinstance(snowflake.CODE, Repetition):
            j, t = index
            return {
                'W': (((j-1, t), index), 0),
                'E': ((index, (j+1, t)), 1),
                'D': (((j, t-1), index), 0),
                'U': ((index, (j, t+1)), 1),
            }
        elif snowflake._rotated:
            i, j, t = index
            neighbors = {}
            for pointer, (di, dj, dt) in _ROTATED_NEIGHBOR_OFFSETS.items():
                neighbor = (i+di, j+dj, t+dt)
                neighbors[pointer] = ((neighbor, index), 0) if neighbor < index else ((index, neighbor), 1)
            return neighbors
        else:  # unrotated surface code
            i, j, t = index
            return {
                'NWD': (((i-1, j-1, t-1), index), 0),
                'N': (((i-1, j, t), index), 0),
                'NU': (((i-1, j, t+1), index), 0),
                'WD': (((i, j-1, t-1), index), 0),
                'W': (((i, j-1, t), index), 0),
                'D': (((i, j, t-1), index), 0),
                'U': ((index, (i, j, t+1)), 1),
                'E': ((index, (i, j+1, t)), 1),
                'EU': ((index, (i, j+1, t+1)), 1),
                'SD': ((index, (i+1, j, t-1)), 1),
                'S': ((index, (i+1, j, t)), 1),
                'SEU': ((index, (i+1, j+1, t+1)), 1),
            }

    def __repr__(self) -> str:
        return f'decoders.snowflake._Node({self._SNOWFLAKE}, {self.INDEX})'
    
    def __str__(self) -> str:
        return str(self.INDEX)

    @property
    def INDEX(self):
        """The index of this node."""
        return self._INDEX

    @property
    def ID(self):
        """The unique ID of this node."""
        return self._ID

    @property
    def FRIENDSHIP(self):
        """The node's connection for communicating with other nodes."""
        return self._FRIENDSHIP

    @property
    def NEIGHBORS(self):
        """Maps each pointer direction to an incident edge and the neighbor's endpoint index."""
        return self._NEIGHBORS

    @property
    def UNROOTER(self):
        """The unrooting process used by this node."""
        return self._UNROOTER

    def label(self, show_2_1_schedule_variables=True):
        cid = str(self.cid) if self.cid != RESET else 'R'
        if show_2_1_schedule_variables:
            if self.grown:
                grown_half = "'" if self.whole else ":"
            else:
                grown_half = "" if self.whole else "."
        else:
            grown_half = ""
        return cid + grown_half

    def reset(self):
        """Factory reset."""

        self.active = False
        self.whole = True
        self.cid = self.ID
        self.defect = False
        self.pointer: direction = 'C'
        self.grown = False
        self.unrooted = False

        self.next_active = False
        self.next_whole = True
        self.next_cid = self.ID
        self.next_defect = False
        self.next_pointer: direction = 'C'
        self.next_grown = False
        self.next_unrooted = False

        self.busy = False
        self.access: dict[direction, _Node] = {}

    def _reset_cycle_flags(self):
        self.grown = self.next_grown = False
        self.unrooted = self.next_unrooted = False

    def _drop_to(self, below: '_Node'):
        below.next_defect = self.defect
        below.next_active = self.active
        below.next_cid = self._SNOWFLAKE.id_below(self.cid)
        below.next_pointer = self.pointer
        below.next_whole = self.whole

    def update_after_drop(self):
        """Update unphysicals after a drop.
        
        Set ``[attribute]`` := ``next_[attribute]``.
        For nodes in top sheet of viewing window, this equals ``reset``.
        """
        self.defect = self.next_defect
        self.active = self.next_active
        self.cid = self.next_cid
        self.pointer = self.next_pointer
        self.whole = self.next_whole
        # NEED NOT RESET...
        # `next_defect` as value correct for next use in `syncing`
        # `next_active` as always overwritten in `syncing` before next used in `update_after_merging`
        # `next_cid` as value correct for next use in `flooding`
        # `next_pointer` as always overwritten in `drop` before next used in `update_after_drop`
        # `next_whole` as always overwritten in `drop` before next used in `update_after_drop`

    def grow(self) -> list[Edge] | None:
        """Grow if active, then find broken pointers.
        
        Used only in 1:1 schedule.
        """
        grown_edges = self._grow() if self.active else None
        self.FRIENDSHIP.find_broken_pointers()
        return grown_edges

    def grow_whole(self) -> list[Edge] | None:
        """Grow if active and whole, then find broken pointers."""
        grown_edges = None
        if self.active and self.whole:
            grown_edges = self._grow()
            self.grown = True
            self.next_grown = True
        self.FRIENDSHIP.find_broken_pointers()
        return grown_edges

    def grow_half(self) -> list[Edge] | None:
        """Clear the unrooting flags and grow if eligible.

        Return ``None`` if ineligible, or the newly fully grown edges (possibly empty).
        """
        self.unrooted = False
        self.next_unrooted = False
        if self.active and not self.whole and not self.grown:
            return self._grow()
        return None
    
    def _init_adjacency(self):
        s = self.SNOWFLAKE
        self._adjacency = tuple(
            (pointer, s.EDGES[e], s.NODES[e[index]])
            for pointer, (e, index) in self.NEIGHBORS.items()
        )

    def _grow(self) -> list[Edge]:
        """Increment incident edge growth and return the newly fully grown edges."""
        s = self.SNOWFLAKE
        edges_to_grow = {
            e for e, _ in self.NEIGHBORS.values()
            if s.EDGES[e].growth in s._ACTIVE_GROWTH_VALUES
        }
        newly_full = []
        for e in edges_to_grow:
            edge = s.EDGES[e]
            edge.growth += Growth.INCREMENT
            if edge.growth is Growth.FULL:
                newly_full.append(e)
        self.whole ^= True
        return newly_full

    def update_access(self):
        """Update access.
        
        Call after growth has changed. This method is unphysical.
        """
        self.access = {
            pointer: neighbor for pointer, edge, neighbor in self._adjacency
            if edge.growth is Growth.FULL
        }

    def syncing(self) -> '_Node | None':
        """Update activity and return the pointee if a defect was pushed to it."""
        detector_defect = not self._IS_BOUNDARY and self.defect
        pushed_to = None
        if self.pointer == 'C':
            self.next_active = detector_defect
        elif self.FRIENDSHIP.pointing_to_nothing:
            if detector_defect:  # start unrooting `self`
                self.busy = True
                self.UNROOTER.start_in_merging()
        else:
            pointee = self.access[self.pointer]
            self.next_active = pointee.active
            if detector_defect:  # PUSH DEFECT
                self.busy = True
                # relay along pointer
                pointee.next_defect ^= True
                self.next_defect ^= True
                # flip edge used by pointer
                e, _ = self.NEIGHBORS[self.pointer]
                self.SNOWFLAKE.EDGES[e].correction ^= True
                pushed_to = pointee
        if self.active != self.next_active:
            self.busy = True
        return pushed_to

    def update_after_merging(self):
        """``next_{cid, defect, active, unrooted, grown}`` -> ``{cid, defect, active, unrooted, grown}``."""
        self.cid = self.next_cid
        self.defect = self.next_defect
        self.active = self.next_active
        self.unrooted = self.next_unrooted
        self.grown = self.next_grown
        # NEED NOT RESET...
        # `next_cid` as value correct for next use in `flooding`
        # `next_defect` as value correct for next use in `syncing`
        # `next_active` as always overwritten in `syncing` before next used in `update_after_merging`
        # `next_unrooted` as value correct (unless edited) for next use in `update_after_merging`
        # `next_grown` as value correct for next use in `flooding`


class _SparseNode(_Node):
    """Use cached sheet and slot indices for edge growth and access."""

    _HALF_GROWTH = int(Growth.HALF)
    _FULL_GROWTH = int(Growth.FULL)

    def _init_adjacency(self):
        s = self.SNOWFLAKE
        self._edge_sheets = cast(_EdgeRing, s._edge_ring).sheets
        adjacency: list[tuple[direction, int, int, _Node, Edge]] = []
        for pointer, (e, index) in self.NEIGHBORS.items():
            edge = cast(_RingEdge, s.EDGES[e])
            adjacency.append((pointer, edge.layer, edge.slot, s.NODES[e[index]], e))
        self._ring_adjacency = tuple(adjacency)

    def _grow(self) -> list[Edge]:
        newly_full = []
        sheets = self._edge_sheets
        half, full = self._HALF_GROWTH, self._FULL_GROWTH
        for _, layer, slot, _, index in self._ring_adjacency:
            state = sheets[layer].state
            value = state[slot]
            growth = value & GROWTH_MASK
            if growth < full:
                state[slot] = value + 1
                if growth == half:
                    newly_full.append(index)
        self.whole ^= True
        return newly_full

    def update_access(self):
        sheets = self._edge_sheets
        full = self._FULL_GROWTH
        self.access = {
            pointer: neighbor
            for pointer, layer, slot, neighbor, _ in self._ring_adjacency
            if sheets[layer].state[slot] & GROWTH_MASK == full
        }


class Friendship(abc.ABC):
    """The type of connection for communicating
    ``defect, active, cid, pointer`` information.
    """

    def __init__(self, node: _Node) -> None:
        self._NODE = node

    @property
    def NODE(self):
        """The node this friendship belongs to."""
        return self._NODE

    def drop(self):
        """Drop information to node immediately below."""
        self.NODE._reset_cycle_flags()

    def find_broken_pointers(self):
        """Start unrooting during grow_whole
        if in bottom sheet of viewing window and point downward.
        """

    @property
    def pointing_to_nothing(self):
        """Whether the node points to a nonexistent neighbor during syncing."""
        return False


class NodeFriendship(Friendship):
    """Friendship with node immediately below.
    
    Extends ``Friendship``.
    """

    def __init__(self, node: _Node) -> None:
        self._DROPEE = node.SNOWFLAKE.CODE.raise_node(
            node.INDEX,
            delta_t=-1,
        )
        super().__init__(node)

    @property
    def DROPEE(self):
        """Index of the node immediately below."""
        return self._DROPEE

    def drop(self):
        super().drop()
        node = self.NODE
        node._drop_to(node.SNOWFLAKE.NODES[self.DROPEE])

class TopSheetFriendship(NodeFriendship):
    """Friendship for nodes in top sheet of decoding window.
    
    Extends ``NodeFriendship``.
    After a drop, these nodes must reset ``next_active`` and ``next_defect``.
    """

    def drop(self):
        super().drop()
        self.NODE.next_defect = False
        self.NODE.next_active = False


class EagerFriendship(Friendship):
    """'Eager' friendship for nodes in the bottom sheet of the decoding window.
    
    Extends ``Friendship``.
    Only nodes whose time index is 0 have this friendship.
    'Eager' because it eagerly unroots.
    """

    def find_broken_pointers(self):
        if 'D' in self.NODE.pointer:
            self.NODE.UNROOTER.start_in_grow()


class LazyFriendship(Friendship):
    """'Lazy' friendship for nodes in the bottom sheet of the decoding window.
    
    Extends ``Friendship``.
    Only nodes whose time index is 0 have this friendship.
    'Lazy' because it lazily unroots.
    """

    @property
    def pointing_to_nothing(self):
        return 'D' in self.NODE.pointer


class _Merger(abc.ABC):
    """The class providing ``_Node.merging``."""

    def __init__(self, node: _Node) -> None:
        self._NODE = node

    @abc.abstractmethod
    def merging(self, whole: bool) -> _Node | None:
        """Advance 1 merging timestep.
        
        The emergent effect of each node running this method repeatedly
        is the merging of clusters.

        Return the node that received a defect, if any.
        """


class _SlowMerger(_Merger):
    """Provider for ``_Node.merging`` which syncs before it floods.
    
    Extends ``_Merger``.
    """

    def merging(self, whole):
        self._NODE.busy = False
        pushed_to = self._NODE.syncing()
        self._NODE.UNROOTER.flooding(whole)
        return pushed_to


class _FastMerger(_Merger):
    """Provider for ``_Node.merging`` which floods before it syncs.
    
    Extends ``_Merger``.
    """

    def merging(self, whole):
        self._NODE.busy = False
        self._NODE.UNROOTER.flooding(whole)
        return self._NODE.syncing()


class _Schedule(abc.ABC):
    """Abstract base class for the cluster growth schedule."""

    growth_rounds: tuple[tuple[bool, Callable[[_Node], list[Edge] | None]], ...]
    """Pairs of the merging ``whole`` flag and the node growth operation."""
    final_stage: Stage

    def __init__(self, snowflake: Snowflake) -> None:
        self._SNOWFLAKE = snowflake

    @abc.abstractmethod
    def finish_decode(
        self,
        log_history: Literal[False, 'fine', 'coarse'] = False,
        time_only: Literal['all', 'merging', 'unrooting'] = 'merging',
    ) -> int:
        """Perform the rest of the decoding cycle after drop.
        
        :param log_history: As in ``decode`` inputs.
        :param time_only: As in ``decode`` inputs.
        
        :return runtime: Number of timesteps to complete decoding cycle.
        """

    @abc.abstractmethod
    def grow(self):
        """Make all nodes perform a ``grow``."""


class _OneOne(_Schedule):
    """The 1:1 cluster growth schedule.
    
    Extends ``_Schedule``.
    """

    growth_rounds = ((True, _Node.grow),)
    final_stage = Stage.MERGING_WHOLE

    def finish_decode(self, log_history, time_only):
        self._SNOWFLAKE._stage += Stage.INCREMENT
        self.grow()
        if log_history == 'fine': self._SNOWFLAKE.append_history()
        self._SNOWFLAKE._stage += Stage.INCREMENT
        runtime = self._SNOWFLAKE.merge(
            whole=True,
            log_history=log_history,
            time_only=time_only,
        )
        if time_only == 'all':
            runtime += 1
        return runtime
    
    def grow(self):
        for node in self._SNOWFLAKE.NODES.values():
            node.grow()
        for node in self._SNOWFLAKE.NODES.values():
            node.update_access()  # TODO: speed up by changing just the accesses affected


class _TwoOne(_Schedule):
    """The 2:1 cluster growth schedule.
    
    Extends ``_Schedule``.
    """

    growth_rounds = ((True, _Node.grow_whole), (False, _Node.grow_half))
    final_stage = Stage.MERGING_HALF

    def finish_decode(self, log_history, time_only):
        runtime = 0
        for whole, _ in self.growth_rounds:
            if not self.grow(whole):
                break
            self._SNOWFLAKE._stage += Stage.INCREMENT
            runtime += time_only == 'all'
            if log_history == 'fine': self._SNOWFLAKE.append_history()
            self._SNOWFLAKE._stage += Stage.INCREMENT
            runtime += self._SNOWFLAKE.merge(
                whole,
                log_history,
                time_only=time_only,
            )
        return runtime
    
    def grow(self, whole: bool) -> bool:
        """Apply growth and report whether the phase needs a merge."""
        nodes = self._SNOWFLAKE.NODES.values()
        if whole:
            for node in nodes:
                node.grow_whole()
        else:
            grew = False
            for node in nodes:
                grew |= node.grow_half() is not None
            if not grew and self._SNOWFLAKE._skip_idle_half:
                # Clearing unrooted flags alone preserves the whole-merge fixed point.
                return False
        for node in nodes:
            node.update_access()  # TODO: speed up by changing just the accesses affected
        return True


class _FullUnrooter:
    """Reset the CID and pointer of each node in the amputated cluster.

    Further merging timesteps rebuild the pointer tree.
    """

    def __init__(self, node: _Node):
        """Input: ``node`` the node the unrooter belongs to."""
        self._NODE = node
        """The node this unrooter belongs to."""

    def _compare_cid(self, pointer: direction, neighbor: _Node):
        """Update ``next_cid`` depending on ``neighbor.cid``."""
        if neighbor.cid < self._NODE.next_cid:
            self._NODE.busy = True
            self._NODE.pointer = pointer
            self._NODE.next_cid = neighbor.cid

    def _check_grown(self, neighbor: _Node):
        """Update ``next_grown`` depending on ``neighbor.grown``."""
        if neighbor.grown and not self._NODE.next_grown:
            self._NODE.busy = True
            self._NODE.next_grown = True

    def start_in_merging(self):
        """Start unrooting the node in the merging stage."""
        # TODO: move self._NODE.busy into here
        self._NODE.next_cid = RESET
        self._NODE.pointer = 'C'
        # NEED NOT RESET...
        # `next_cid` as always overwritten in `NODE.flooding`
        # `next_pointer` as always overwritten in `drop` before next used in `NODE.update_after_drop`

    def start_in_grow(self):
        """Start unrooting the node in the grow stage."""
        self._NODE.cid = RESET
        self._NODE.pointer = 'C'
        # NEED NOT RESET...
        # `next_cid` as always overwritten in `NODE.flooding`
        # `next_pointer` as always overwritten in `drop` before next used in `NODE.update_after_drop`
    
    def flooding(self, whole: bool):
        """Update the pointer and CID based on accessible neighbors.

        :param whole: whether to also relay growth from neighbors.
        """
        if self._NODE.cid == RESET:  # finish unrooting `self._NODE`
            self._NODE.busy = True
            self._NODE.next_cid = self._NODE.ID
            self._NODE.next_unrooted = True
        else:
            for pointer, neighbor in self._NODE.access.items():
                if neighbor.cid == RESET:
                    if not self._NODE.unrooted:  # start unrooting `self._NODE`
                        self._NODE.busy = True
                        self.start_in_merging()
                        break
                else:
                    self._compare_cid(pointer, neighbor)
                if whole:
                    self._check_grown(neighbor)


class _Edge(NodeEdgeMixin):
    """Edge for Snowflake.
    
    Extends ``NodeEdgeMixin``.
    """

    def __init__(self, snowflake: Snowflake, index: Edge) -> None:
        """
        :param snowflake: the decoder the edge belongs to.
        :param INDEX: index of edge.
        """
        self._SNOWFLAKE = snowflake
        self._INDEX = index
        lowness = sum(v[snowflake.CODE.TIME_AXIS] == 0 for v in index)
        self._CONTACT = EdgeContact(self) if lowness == 0 else FloorContact(self)
        self.growth: Growth
        """The current growth value of this edge."""
        self.correction: bool
        """Whether the edge is in the correction."""
        self.reset()

    def __repr__(self) -> str:
        return f'decoders.snowflake._Edge({self.SNOWFLAKE}, {self.INDEX})'
    
    def __str__(self) -> str:
        return str(self.INDEX)

    @property
    def INDEX(self):
        """The index of this edge."""
        return self._INDEX

    @property
    def CONTACT(self):
        """The edge's connection for communicating, analogous to ``FRIENDSHIP`` for nodes."""
        return self._CONTACT

    def reset(self):
        """Factory reset."""

        self.growth = Growth.UNGROWN
        self.correction = False

        self.next_growth = Growth.UNGROWN
        self.next_correction = False

    def _drop_to(self, below: '_Edge'):
        below.next_growth = self.growth
        below.next_correction = self.correction

    def update_after_drop(self):
        """Update unphysicals after a drop.
        
        Set ``[attribute]`` := ``next_[attribute]``.
        For edges in ``self.CODE.SCHEME.BUFFER_EDGES``,
        this equals ``reset``.
        """
        self.growth = self.next_growth
        self.correction = self.next_correction


class _RingEdge(_Edge):
    """Expose edge state at a fixed logical location in the rotating sheets."""

    _GROWTH_VALUES = (Growth.UNGROWN, Growth.HALF, Growth.FULL, Growth.BURNT)

    def __init__(self, snowflake: Snowflake, index: Edge, ring: _EdgeRing):
        self.layer, self.slot = ring.location(snowflake.CODE, index)
        self._sheets = ring.sheets
        super().__init__(snowflake, index)

    @property
    def growth(self):
        return self._GROWTH_VALUES[self._sheets[self.layer].state[self.slot] & GROWTH_MASK]

    @growth.setter
    def growth(self, value: Growth):
        state = self._sheets[self.layer].state
        state[self.slot] = (state[self.slot] & CORRECTION_BIT) | (value & GROWTH_MASK)

    @property
    def correction(self):
        return bool(self._sheets[self.layer].state[self.slot] & CORRECTION_BIT)

    @correction.setter
    def correction(self, value: bool):
        sheet = self._sheets[self.layer]
        if value:
            sheet.state[self.slot] |= CORRECTION_BIT
            sheet.corrected.add(self.slot)
        else:
            sheet.state[self.slot] &= GROWTH_MASK
            sheet.corrected.discard(self.slot)


class _Contact(abc.ABC):
    """The type of connection for communicating
    ``growth, correction`` information.
    """

    def __init__(self, edge: _Edge) -> None:
        self._EDGE = edge

    @property
    def EDGE(self):
        """The edge this contact belongs to."""
        return self._EDGE

    @abc.abstractmethod
    def drop(self):
        """Drop information to edge or floor immediately below."""


class EdgeContact(_Contact):
    """Contact with edge immediately below.
    
    Extends ``_Contact``.
    """

    def __init__(self, edge: _Edge) -> None:
        code = edge.SNOWFLAKE.CODE
        self._DROPEE = code.raise_edge(edge.INDEX, delta_t=-1)
        super().__init__(edge)

    @property
    def DROPEE(self):
        """Index of the edge immediately below."""
        return self._DROPEE

    def drop(self):
        edge = self.EDGE
        edge._drop_to(edge.SNOWFLAKE.EDGES[self.DROPEE])


class FloorContact(_Contact):
    """Contact for edges in commit region.
    
    Extends ``_Contact``.
    Only edges in the bottom sheet of the viewing window
    have this contact.
    """

    def drop(self):
        frugal: Frugal = self.EDGE.SNOWFLAKE.CODE.SCHEME # type: ignore
        if self.EDGE.correction:
            frugal.pairs.load(self.EDGE.INDEX)
