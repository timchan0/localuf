import abc
from abc import abstractmethod
from collections.abc import Iterable, Iterator
from functools import partial
import itertools
import math
import sys
from typing import Literal, TYPE_CHECKING

try:
    from typing import override  # py>=3.12
except ImportError:  # pragma: no cover
    from typing_extensions import override

from localuf import constants
from localuf.noise import CodeCapacity
from localuf.type_aliases import DecodingScheme, Edge, Node, MetricName
from localuf._pairs import LogicalCounter, Pairs
from localuf._determinants import Determinant, SpaceDeterminant, SpaceTimeDeterminant


if TYPE_CHECKING:
    from localuf._base_classes import Code, Decoder
    from localuf.decoders.snowflake.main import Snowflake


def streaming_heights(
    d: int,
    scheme: DecodingScheme,
    commit_height: int | None = None,
    buffer_height: int | None = None,
) -> tuple[int, int]:
    """Fill in the default commit and buffer heights for a streaming scheme."""
    default_commit, default_buffer = (d, d) if scheme == 'forward' else (1, 2 * (d // 2))
    return (
        default_commit if commit_height is None else commit_height,
        default_buffer if buffer_height is None else buffer_height,
    )


class Scheme(abc.ABC):
    """Abstract base class for decoding scheme of a CSS code."""

    def __init__(self, code: 'Code'):
        """Input: ``code`` the CSS code."""
        self._CODE = code
        """The CSS code."""
        self._DETERMINANT: Determinant
        """Object to determine whether a node is a boundary."""

    @property
    @abc.abstractmethod
    def WINDOW_HEIGHT(self) -> int:
        """Total height of decoding graph G or sliding window W."""

    @abc.abstractmethod
    def get_logical_error(self, leftover: set[Edge]) -> int:
        """See ``Code.get_logical_error``."""

    def is_boundary(self, v: Node):
        """See ``Code.is_boundary``."""
        return self._DETERMINANT.is_boundary(v)

    @abc.abstractmethod
    def run(
        self,
        decoder: 'Decoder',
        noise_level: float,
        n: int,
        **kwargs,
    ) -> tuple[int, int | float]:
        """Simulate multiple decoding cycles at a given noise level.
        
        
        :param decoder: The decoder.
        :param noise_level: The noise level.
        :param n: Depends on the decoding scheme.
            If the scheme is 'batch',
            then ``n`` is decoding cycle count.
            If the scheme is 'global batch',
            then ``n`` is slenderness := (layer count / code distance),
            where layer count := measurement round count + 1.
            If the scheme is 'forward',
            then ``n`` is the number of decoding cycles in the steady state.
            If the scheme is 'frugal',
            then ``n`` is decoding cycle count in the steady state, divided by the code distance.
            For Snowflake, there is one decoding cycle per stabiliser measurement round.
        
        :return logical_error_count: Logical error count.
        :return slenderness: Decoding cycle count
            if noise is code capacity; else, (total layer count / code distance).
        """

    @abc.abstractmethod
    def sim_cycles_given_weight(
            self,
            decoder: 'Decoder',
            weight: int | tuple[int, ...],
            n: int,
    ) -> tuple[int, int]:
        """Simulate ``n`` decoding cycles given ``weight``.
        
        
        :param decoder: the decoder.
        :param weight: the weight of the error.
        :param n: decoding cycle count.
        
        :return failure_count: Failure count.
        :return n: decoding cycle count.
        """


class Batch(Scheme):
    """Batch decoding scheme.
    
    Extends ``Scheme``.
    """

    @staticmethod
    def __str__() -> str:
        return 'batch'

    def __init__(self, code: 'Code', window_height: int):
        """Additional inputs: ``window_height`` the height of the batch."""
        super().__init__(code)
        self._WINDOW_HEIGHT = window_height
        self._DETERMINANT = SpaceDeterminant(code.D, code.LONG_AXIS)

    @property
    def WINDOW_HEIGHT(self): return self._WINDOW_HEIGHT

    @override
    def run(self, decoder: 'Decoder', noise_level: float, n: int):
        # this assumes logical error count per batch << 1
        m = sum(self._sim_cycle_given_p(decoder, noise_level) for _ in itertools.repeat(None, n))
        return (m, n if isinstance(self._CODE.NOISE, CodeCapacity)
            else self.WINDOW_HEIGHT * n / self._CODE.D)

    @override
    def get_logical_error(self, leftover):
        """Return logical error count parity in ``leftover``."""
        flip_count: int = 0
        for u, _ in leftover:
            flip_count += (u[self._CODE.LONG_AXIS] == -1)
        return flip_count % 2

    def _sim_cycle_given_p(self, decoder: 'Decoder', noise_level: float) -> int:
        """Simulate a decoding cycle at a given noise level.
        
        
        :param decoder: the decoder.
        :param noise_level: noise level.
        
        :return logical_error: ``0`` if success else ``1``.
        """
        error = self._CODE.make_error(noise_level)
        return self._sim_cycle_given_error(decoder, error)

    def _sim_cycle_given_error(self, decoder: 'Decoder', error: set[Edge]):
        """Simulate a decoding cycle given ``error``.
        
        
        :param error: the set of bitflipped edges.
        
        :return logical_error: ``0`` if success else ``1``.
        """
        syndrome = self._CODE.get_syndrome(error)
        decoder.reset()
        decoder.decode(syndrome)
        leftover = error ^ decoder.correction
        return self.get_logical_error(leftover)

    @override
    def sim_cycles_given_weight(self, decoder, weight, n):
        m = 0
        for _ in itertools.repeat(None, n):
            error = self._CODE.NOISE.force_error(weight)
            m += self._sim_cycle_given_error(decoder, error)
        return m, n


class Global(Batch):
    """Global batch decoding scheme.
    
    Extends ``Batch``.
    """

    @staticmethod
    def __str__() -> str:
        return 'global batch'

    def __init__(self, code: 'Code', window_height: int):
        self.pairs = Pairs()
        """Set of node pairs defining free anyon strings, used to count logical error strings."""
        super().__init__(code, window_height)

    def reset(self):
        """Factory reset."""
        self.pairs.reset()

    @override
    def run(self, decoder: 'Decoder', noise_level: float, n: int):
        # `slenderness = n` assumes the following:
        assert self.WINDOW_HEIGHT == self._CODE.D * n
        self.reset()
        m = self._sim_cycle_given_p(decoder, noise_level)
        return m, n

    @override
    def get_logical_error(self, leftover: set[Edge]):
        """Count logical errors in ``leftover``."""
        for e in leftover:
            self.pairs.load(e)
        error_count: int = 0
        for u, v in self.pairs.as_set:
            pair_separation = abs(u[self._CODE.LONG_AXIS] - v[self._CODE.LONG_AXIS])
            if pair_separation == self._CODE.D:
                error_count += 1
        return error_count


class _Streaming(Scheme):
    """Abstract base class for stream decoding schemes.
    
    Extends ``Scheme``.
    """

    def __init__(
            self,
            code: 'Code',
            commit_height: int,
            buffer_height: int,
            commit_edges: tuple[Edge, ...],
    ):
        """
        :param commit_height: The height of the commit region.
        :param buffer_height: The height of the buffer region.
        :param commit_edges: The edges in the commit region.
        """
        super().__init__(code)
        self._COMMIT_HEIGHT = commit_height
        """The height of the commit region."""
        self._BUFFER_HEIGHT = buffer_height
        """The height of the buffer region."""
        self._COMMIT_EDGES = commit_edges
        """The edges of the commit region."""
        self._BUFFER_EDGES = tuple(set(code.EDGES) - set(commit_edges))
        """The edges of the buffer region."""
        self._DETERMINANT = SpaceTimeDeterminant(
            d=code.D,
            long_axis=code.LONG_AXIS,
            time_axis=code.TIME_AXIS,
            window_height=self.WINDOW_HEIGHT,
        )
        self.pairs = Pairs()
        """Set of node pairs defining free anyon strings, used to count logical error strings."""
        self._LOGICAL_COUNTER = LogicalCounter(
            d=code.D,
            commit_height=commit_height,
            long_axis=code.LONG_AXIS,
            time_axis=code.TIME_AXIS,
        )
        """Object for ``get_logical_error``."""
        self.step_counts = []
        """A list in which each entry is the decoder timestep count of ``d`` decoding cycles.
        Populated when ``run`` is called.
        """

    @property
    def WINDOW_HEIGHT(self): return self._COMMIT_HEIGHT + self._BUFFER_HEIGHT

    @abstractmethod
    def reset(self):
        """Factory reset."""
        self.pairs.reset()
        self.step_counts.clear()

    @override
    def get_logical_error(self):
        """Count logical errors completed in current commit.
        
        
        :return logical_error_count: The number of logical errors,
            i.e. paths between opposite boundaries,
            completed by the leftover in the current commit region.
        
        Side effect:
        Update ``self.pairs`` with error strings ending
        at the future boundary of the commit region.
        """
        error_count, self.pairs = self._LOGICAL_COUNTER.count(self.pairs)
        return error_count
    
    def sim_cycles_given_weight(self, decoder, weight, n):
        raise NotImplementedError("Not implemented for streaming schemes.")


class Forward(_Streaming):
    """Forward decoding scheme. Also known as overlapping recovery method.
    
    Extends ``_Streaming``.
    """

    step_counts: list[int | tuple[int, int] | None]
    history: list[tuple[set[Edge], set[Edge], set[Node]]]
    """A list of tuples (error, leftover, artificial defects) for each cycle."""

    @staticmethod
    def __str__() -> str:
        return 'forward'

    @override
    def reset(self):
        super().reset()
        try: del self.history
        except: pass

    def _make_error(
            self,
            buffer_leftover: set[Edge],
            noise_level: float,
            exclude_future_boundary: bool = False,
    ):
        """Lower ``buffer_leftover`` by commit height
        and sample edges from freshly discovered region with probability ``noise_level``.
        
        
        :param buffer_leftover: the current error in the buffer region.
        :param noise_level: probability for an edge to bitflip.
        :param exclude_future_boundary: passed to ``self._CODE.make_error``.
        
        :return error: The set of bitflipped edges.
        """
        # lower `buffer_leftover` by commit height
        seen: set[Edge] = set()
        for e in buffer_leftover:
            seen.add(self._CODE.raise_edge(e, -self._COMMIT_HEIGHT))
        # populate freshly discovered region with new errors
        unseen = self._CODE.make_error(noise_level, exclude_future_boundary=exclude_future_boundary)
        return seen | unseen

    def _get_leftover(self, error: set[Edge], correction: set[Edge]):
        """Sequentially compose ``error`` and commit region of ``correction``.
        
        
        :param error: the set of bitflipped edges in the window.
        :param correction: the decoder output for the whole window.
        
        
        :return commit_leftover: The leftover, i.e. sequential composition of ``error`` and ``correction``, in the commit region.
        :return buffer_leftover: The part of ``error`` in the buffer region.
        """
        commit_leftover = error.intersection(self._COMMIT_EDGES) ^ correction.intersection(self._COMMIT_EDGES)
        buffer_leftover = error.intersection(self._BUFFER_EDGES)
        return commit_leftover, buffer_leftover

    @override
    def get_logical_error(self, commit_leftover: set[Edge]):
        """Count logical errors completed in current commit.
        
        :param commit_leftover: the leftover in the commit region.
        """
        for e in commit_leftover:
            self.pairs.load(e)
        return super().get_logical_error()

    def _get_syndrome(
            self,
            commit_leftover: set[Edge],
            error: set[Edge],
    ):
        """Get syndrome of ``error`` accounting for artificial defects due to previous commit."""
        artificial_defects = self._get_artificial_defects(commit_leftover)
        return self._CODE.get_syndrome(error) ^ artificial_defects

    def _get_artificial_defects(self, commit_leftover: set[Edge]):
        """Get artificial defects due to ``commit_leftover``.
        
        See Skoric et al. [arXiv:2209.08552v2, Section I B]
        for artificial defect definition.
        """
        commit_syndrome = self._CODE.get_syndrome(commit_leftover)
        return {self._CODE.raise_node(v, -self._COMMIT_HEIGHT) for v in commit_syndrome
                if v[self._CODE.TIME_AXIS] == self._COMMIT_HEIGHT}

    def _make_error_in_buffer_region(self, noise_level: float):
        """Sample edges from buffer region.
        
        
        :param noise_level: Characteristic probability if circuit-level noise;
            else, bitflip probability.
        
        
        :return error: The set of bitflipped edges in the buffer region.
            Each edge bitflips with probability defined by its multiplicity
            if circuit-level noise; else, probability ``noise_level``.
        """
        # TODO: test this method
        if self._COMMIT_HEIGHT >= self._BUFFER_HEIGHT:
            error = self._CODE.make_error(noise_level)
        else:
            rep_count = math.ceil(self._BUFFER_HEIGHT / self._COMMIT_HEIGHT)
            error: set[Edge] = set()
            for _ in itertools.repeat(None, rep_count):
                error = self._make_error(error, noise_level)
        return error & set(self._BUFFER_EDGES)
    
    @override
    def run(
            self,
            decoder: 'Decoder',
            noise_level: float,
            n: int,
            draw=False,
            log_history=False,
            **kwargs_for_draw_run,
    ):
        """Simulate ``n`` decoding cycles (in the steady state), for analysing accuracy and throughput.
        
        
        :param decoder: the decoder.
        :param noise_level: The noise level to simulate.
        :param n: is decoding cycle count in the steady state.
        
        :return failure_count: Failure count.
        :return slenderness: (total layer count / code distance).
        
        Side effect: Populate ``self.step_counts`` with ``n`` entries,
        each being the step count of one decoding cycle in the steady state.
        """
        log_history |= draw
        self.reset()
        if n < 1: raise ValueError("n must be positive integer.")
        m = 0
        commit_leftover: set[Edge] = set()
        buffer_leftover = self._make_error_in_buffer_region(noise_level)
        # `cleanse_count` additional decoding cycles ensures window is free of defects
        cleanse_count = self.WINDOW_HEIGHT // self._COMMIT_HEIGHT
        # If F is the last freshly discovered region of edges that can flip (that excludes a future boundary),
        # then `cleanse_count` is the number of decoding cycles needed for F to be fully in the commit region.
        # If F includes the future boundary, then need 1 more than this.
        if log_history:
            self.history = []
        for instantaneous_noise_level, time, exclude_future_boundary in itertools.chain(
            itertools.repeat((noise_level, True, False), n),
            itertools.repeat((noise_level, False, True), 1),
            itertools.repeat((0, False, False), cleanse_count),
        ):
            error = self._make_error(
                buffer_leftover,
                instantaneous_noise_level,
                exclude_future_boundary=exclude_future_boundary,
            )
            artificial_defects = self._get_artificial_defects(commit_leftover)
            syndrome = self._CODE.get_syndrome(error) ^ artificial_defects
            decoder.reset()
            step_count = decoder.decode(syndrome)
            if time:
                self.step_counts.append(step_count)
            commit_leftover, buffer_leftover = self._get_leftover(error, decoder.correction)
            if log_history:
                self.history.append((error, commit_leftover | buffer_leftover, artificial_defects))
            m += self.get_logical_error(commit_leftover)
        if draw:
            self._draw_run(**kwargs_for_draw_run)
        return m, (self._BUFFER_HEIGHT + (n+1)*self._COMMIT_HEIGHT) / self._CODE.D

    def _draw_run(
        self,
        fig_width: float | None = None,
        x_offset=constants.STREAM_X_OFFSET,
        subplot_hspace=-0.1,
    ):
        """Draw the history of ``self.run``."""
        import matplotlib.pyplot as plt
        column_count, row_count = len(self.history), 2
        if fig_width is None:
            fig_width = 1.5 if self._CODE.DIMENSION==2 else self._CODE.D*3/5
        plt.figure(figsize=(
            fig_width * column_count,
            fig_width * row_count * self.WINDOW_HEIGHT/self._CODE.D
        ))
        for k, (error, leftover, artificial_defects) in enumerate(self.history, start=1):
            for l, edges in enumerate((error, leftover)):
                plt.subplot(row_count, column_count, column_count*l + k)
                self._CODE.draw(
                    edges,
                    syndrome=self._CODE.get_syndrome(edges) ^ artificial_defects,
                    x_offset=x_offset,
                    with_labels=False,
                )
        plt.tight_layout()
        plt.subplots_adjust(hspace=subplot_hspace)


class Frugal(_Streaming):
    """Frugal decoding scheme.
    
    Extends ``_Streaming``.
    """

    @staticmethod
    def __str__() -> str:
        return 'frugal'

    def __init__( self, code, commit_height, buffer_height, commit_edges):
        super().__init__(code, commit_height, buffer_height, commit_edges)
        self.error: set[Edge] = set()
        """The set of flipped edges."""
        self._future_boundary_syndrome: set[Node] = set()
        """The set of defects in the future boundary of the viewing window."""
        self.step_counts: list[int]

    @override
    def reset(self):
        super().reset()
        self.error.clear()
        self._future_boundary_syndrome.clear()

    def advance(
            self,
            prob: float,
            decoder: 'Snowflake',
            exclude_future_boundary: bool = False,
            *,
            _error_rounds: Iterator[set[Edge]] | None = None,
            **kwargs,
    ) -> int:
        """Advance 1 decoding cycle.
        
        
        :param prob: instantaneous noise level.
        :param decoder: the frugal-compatible decoder to use.
            Currently, only Snowflake is supported.
        :param exclude_future_boundary: passed to ``self._CODE.make_error``.
        :param log_history: forwarded to ``decoder.decode``.
        :param time_only: forwarded to ``decoder.decode``.
        :param defects_possible: forwarded to ``decoder.decode``.
        
        :return timestep_count: number of decoder timesteps to complete decoding cycle.
        """
        self._raise_window()
        if _error_rounds is None or prob == 0:
            error = self._CODE.make_error(prob, exclude_future_boundary=exclude_future_boundary)
        else:
            error = next(_error_rounds)
            if exclude_future_boundary:
                self._CODE._exclude_future_boundary_edges(error)
        syndrome = self._load(error)
        return decoder.decode(syndrome, **kwargs)

    def _raise_window(self):
        """Raise window by ``self._COMMIT_HEIGHT`` layers."""
        next_error: set[Edge] = set()
        code = self._CODE
        time_axis = code.TIME_AXIS
        delta_t = -self._COMMIT_HEIGHT
        for e in self.error:
            u, v = e
            if u[time_axis] == 0 or v[time_axis] == 0:
                self.pairs.load(e)
            else:
                next_error.add(code.raise_edge(e, delta_t=delta_t))
        self.error = next_error

    def _load(self, error: set[Edge]):
        """Load incremental ``error``.
        
        :param error: The incremental error, which should never intersect ``self.error``.
        
        :return syndrome: The incremental syndrome due to ``error``.
        
        Side effect: Update ``self.error`` and ``self._future_boundary_syndrome``.
        """
        self.error |= error
        syndrome = {self._CODE.raise_node(v, delta_t=-self._COMMIT_HEIGHT)
            for v in self._future_boundary_syndrome}
        self._future_boundary_syndrome.clear()
        if not error:
            return syndrome

        time_axis = self._CODE.TIME_AXIS
        window_height = self.WINDOW_HEIGHT
        is_boundary = self.is_boundary
        for e in error:
            for v in e:
                if not is_boundary(v):
                    defects = syndrome
                elif v[time_axis] == window_height:
                    defects = self._future_boundary_syndrome
                else:
                    continue
                if v in defects:
                    defects.remove(v)
                else:
                    defects.add(v)
        return syndrome

    @override
    def run(
            self,
            decoder: 'Snowflake',
            noise_level: float,
            n: int,
            draw: Literal[False, 'fine', 'coarse'] = False,
            log_history: Literal[False, 'fine', 'coarse'] = False,
            metrics: Iterable[MetricName] = (),
            time_only: Literal['all', 'merging', 'unrooting'] = 'merging',
            *,
            log_active_depth: bool = False,
            print_progress: bool = False,
            **kwargs_for_draw_decode,
    ):
        """Simulate ``n*d`` decoding cycles (in the steady state).
        
        
        :param decoder: The decoder; currently, only Snowflake is supported.
        :param noise_level: The noise level to simulate.
        :param n: The number of decoding cycles in the steady state, divided by the code distance.
            For Snowflake, there is 1 decoding cycle per stabiliser measurement round.
        :param draw: Whether to draw.
        :param log_history: Whether to populate ``history`` attribute.
        :param metrics: An iterable of metrics to record after each steady-state decoding cycle.
            Supported values are 'throughput', 'swim_distance',
            'unclustered_edge_fraction', 'min_defect_height'.
        :param time_only: Whether runtime includes a timestep
            for each drop, each grow, and each merging step ('all');
            each merging step only ('merging');
            or each unrooting step only ('unrooting').
            Each sample covers ``d`` decoding cycles. In the 1:1 schedule,
            'all' adds ``2*d`` steps per sample to the 'merging' count.
            In the 2:1 schedule, it also adds one step per half phase executed,
            for a fixed total of ``3*d`` extra steps when ``skip_idle_half=False``.
            Use ``add_ignored_timesteps`` for fixed additions and 'all' to count
            the half phases that actually execute with the default 2:1 schedule.
        :param log_active_depth: Whether to count active depths in ``decoder.active_depths``.
            Records the depth before every merging pass, including the final pass
            that finds no busy nodes. This covers the entire run, including warm-up,
            the final noisy cycles, and cleanup. The counter starts empty on each run.
        :param print_progress: Whether to print progress updates.
        :param kwargs_for_draw_decode: passed to ``decoder.draw_decode``
            e.g. ``margins=(0.1, 0.1)``.
        
        :return failure_count: Failure count.
        :return slenderness: The number of noisy decoding cycles, including warm-up
            and the final noisy cycles, divided by the code distance.
        
        Side effect: Populate ``self.step_counts`` with ``n`` entries,
        each being the step count of ``d`` decoding cycles in the steady state.
        """
        d = self._CODE.D
        self.reset()
        if n < 1: raise ValueError("n must be positive integer.")
        decoder.reset()
        if draw:
            log_history = draw
        if log_history:
            decoder.init_history()
        if log_active_depth:
            decoder.log_active_depth = True
        m = 0
        transient_count = math.ceil(self.WINDOW_HEIGHT / self._COMMIT_HEIGHT)
        # require `transient_count` decoding cycles to reach steady state
        cleanse_count = 2 * self.WINDOW_HEIGHT
        # require `cleanse_count` decoding cycles after receiving last sheet of syndrome
        # to guarantee last defect is annihilated
        # TODO: tighten this bound
        # Note: cleanse_count = math.ceil(self.WINDOW_HEIGHT / self._COMMIT_HEIGHT) does NOT work
        # as the committed correction will be incomplete
        noisy_count = transient_count + (n+1)*d
        error_rounds = self._CODE._sample_error_rounds(noise_level, noisy_count)
        advance = self.advance if error_rounds is None else partial(self.advance, _error_rounds=error_rounds)
        total_advance_count = noisy_count + cleanse_count
        completed_advance_count = 0
        for instantaneous_noise_level, advance_count, time, exclude_future_boundary in itertools.chain(
            ((noise_level, transient_count, False, False),),
            itertools.repeat((noise_level, d, True, False), n),
            ((noise_level, d-1, False, False),),
            ((noise_level, 1, False, True),),
            ((0, cleanse_count, False, False),),
        ):
            step_count = 0
            for _ in itertools.repeat(None, advance_count):
                step_count += advance(
                    instantaneous_noise_level,
                    decoder,
                    exclude_future_boundary=exclude_future_boundary,
                    log_history=log_history,
                    metrics=metrics if time else (),
                    noise_level_for_priors=noise_level,
                    time_only=time_only,
                )
                m += self.get_logical_error()
            if time:
                self.step_counts.append(step_count)
            
            if print_progress:
                completed_advance_count += advance_count
                sys.stdout.write('\r')
                sys.stdout.write(f"{completed_advance_count}/{total_advance_count} decoding cycles completed.")
                sys.stdout.flush()
        
        if draw:
            decoder.draw_decode(**kwargs_for_draw_decode)
        return m, transient_count / d + n + 1
    
    def sample_latency(
            self,
            decoder: 'Snowflake',
            noise_level: float,
            draw: Literal[False, 'fine', 'coarse'] = False,
            log_history: Literal[False, 'fine', 'coarse'] = False,
            time_only: Literal['all', 'merging', 'unrooting'] = 'merging',
            **kwargs_for_draw_decode,
    ):
        """Sample the latency of the decoder in the frugal decoding scheme.
        
        This runs a memory experiment of ``self.WINDOW_HEIGHT+1`` measurement rounds
        i.e. ``self.WINDOW_HEIGHT+2`` sheets of syndrome data are produced.
        Assumes commit height is 1.
        
        Inputs same as in ``run``.
        
        :return latency: The number of timesteps
            from receiving the last measurement round to outputting the final correction.
        """
        self.reset()
        decoder.reset()
        if draw:
            log_history = draw
        if log_history:
            decoder.init_history()
        latency = 0
        defects_possible = True
        for instantaneous_noise_level, include_in_latency in itertools.chain(
            itertools.repeat((noise_level, False), self.WINDOW_HEIGHT+1),
            ((noise_level, True),),
            itertools.repeat((0, True), self.WINDOW_HEIGHT-1),
        ):
            if defects_possible and instantaneous_noise_level==0:
                defects_possible = bool(decoder.syndrome)
            step_count = self.advance(
                instantaneous_noise_level,
                decoder,
                exclude_future_boundary=include_in_latency,
                log_history=log_history,
                time_only=time_only,
                defects_possible=defects_possible,
            )
            if include_in_latency:
                latency += step_count
        if draw:
            decoder.draw_decode(**kwargs_for_draw_decode)
        return latency
