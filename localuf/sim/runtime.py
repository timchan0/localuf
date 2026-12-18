"""Module for emulating runtime for Macar, Actis, Snowflake.

Available functions:

* batch
* forward
* frugal
"""

from collections import defaultdict
from collections.abc import Callable
import itertools
from typing import Iterable, Literal, Type

from pandas import DataFrame

from localuf import Surface
from localuf.decoders import Macar, Actis
from localuf.decoders.snowflake import Snowflake
from localuf.type_aliases import CircuitLevelBackend, NoiseModel, StreamingNoiseModel
from localuf._base_classes import Code
from localuf._schemes import Forward, Frugal
from localuf.sim._height_calculator import get_heights


def batch(
        ds: Iterable[int],
        noise_levels: Iterable[float],
        n: int,
        noise: NoiseModel,
        decoder_class: Type[Macar | Actis] = Macar,
        validate_only=True,
        **kwargs_for_Surface,
):
    """Make runtime data of Local UF decoder under batch decoding scheme.
    
    
    :param ds: an iterable of surface code distances.
    :param noise_levels: an iterable of noise levels.
    :param n: sample count.
    :param noise: noise model.
    :param decoder_class: the class of the decoder.
    :param validate_only: whether to time only syndrome validation or the full decoding cycle.
    :param kwargs_for_Surface: passed to ``Surface``, including ``window_height``
        for phenomenological or circuit-level noise.
    
    :return data: A DataFrame where each
        column a (stage, distance, probability);
        row, a runtime sample.
        Stage is either ``SV`` or ``BP``
        which stand for 'syndrome validation' and 'burning & peeling'.
    """
    scheme = 'batch'
    dc: defaultdict[tuple[str, int, float], list[int]] = defaultdict(list)
    for d in ds:
        code = Surface(
            d,
            noise,
            scheme=scheme,
            **kwargs_for_Surface,
        )
        decoder = decoder_class(code)
        for noise_level in noise_levels:
            for _ in itertools.repeat(None, times=n):
                error = code.make_error(noise_level)
                syndrome = code.get_syndrome(error)
                if validate_only:
                    tSV = decoder.validate(syndrome)
                else:
                    tSV, tBP = decoder.decode(syndrome)
                    dc['BP', d, noise_level].append(tBP)
                dc['SV', d, noise_level].append(tSV)
                decoder.reset()
    data = DataFrame(dc).sort_index(axis=1)
    data.columns.set_names(['stage', 'd', 'p'], inplace=True)
    return data


def forward(
        ds: Iterable[int],
        noise_levels: Iterable[float],
        n: int,
        noise: StreamingNoiseModel,
        get_commit_height: Callable[[int], int] | None = None,
        get_buffer_height: Callable[[int], int] | None = None,
        **kwargs_for_Surface,
):
    """Make runtime data of Macar under forward decoding scheme.
    
    Use this function to analyse throughput.
    Latency can be analysed using ``sim.runtime.batch``,
    since the final decoding window of a memory experiment
    resembles that of a batch decoding window.
    
    
    :param ds: same as for ``batch``.
    :param noise_levels: same as for ``batch``.
    :param n: same as for ``batch``.
    :param noise: same as for ``batch``.
    :param kwargs_for_Surface: same as for ``batch``.
    :param get_commit_height: a function with input ``d`` that outputs commit height
        e.g. ``lambda d: 2*(d//2)``.
        If ``None``, commit height is ``d``.
    :param get_buffer_height: a function with input ``d`` that outputs buffer height.
        If ``None``, buffer height is ``d``.
    
    :return: Same format as for ``batch`` with both SV and BP times.
    """
    scheme = 'forward'
    dc: dict[tuple[str, int, float], list[int]] = {}
    for d in ds:
        _, commit_height, buffer_height = get_heights(
            d,
            n,
            scheme,
            get_commit_height=get_commit_height,
            get_buffer_height=get_buffer_height,
        )
        code = Surface(
            d,
            noise,
            scheme=scheme,
            commit_height=commit_height,
            buffer_height=buffer_height,
            **kwargs_for_Surface,
        )
        decoder = Macar(code)
        for noise_level in noise_levels:
            forward: Forward = code.SCHEME # type: ignore
            forward.run(decoder, noise_level, n)
            step_counts: list[tuple[int, int]] = forward.step_counts # type: ignore
            dc['SV', d, noise_level] = [sv for sv, _ in step_counts]
            dc['BP', d, noise_level] = [bp for _, bp in step_counts]
    data = DataFrame(dc).sort_index(axis=1)
    data.columns.set_names(['stage', 'd', 'p'], inplace=True)
    return data


def frugal(
        ds: Iterable[int],
        noise_levels: Iterable[float],
        n: int,
        code_class: Callable[..., Code],
        noise: StreamingNoiseModel,
        time_only: Literal['all', 'merging', 'unrooting'] = 'merging',
        get_commit_height: Callable[[int], int] | None = None,
        get_buffer_height: Callable[[int], int] | None = None,
        print_progress: Literal[False, 'fine', 'coarse'] = False,
        *,
        circuit_level_backend: CircuitLevelBackend | None = None,
        **kwargs_for_Snowflake,
):
    """Sample Snowflake runtime.
    
    
    :param ds: an iterable of surface code distances.
    :param noise_levels: an iterable of noise levels.
    :param n: sample count.
    :param code_class: a code class or factory returning a code.
    :param noise: the noise model.
    :param time_only: whether runtime includes a timestep
        for each drop, each grow, and each merging step ('all');
        each merging step only ('merging');
        or each unrooting step only ('unrooting').
    :param get_commit_height: a function with input ``d`` that outputs commit height.
        If ``None``, commit height is ``1``.
    :param get_buffer_height: a function with input ``d`` that outputs buffer height.
        If ``None``, buffer height is ``2*(d//2)``.
    :param print_progress: whether to print progress.
    :param circuit_level_backend: circuit-level backend passed to ``code_class`` when specified.
    :param kwargs_for_Snowflake: passed to Snowflake
        e.g. ``merger`` decides whether Snowflake's nodes
        flood before syncing (fast) or vice versa (slow) in a merging step.
    
    Output: ``data`` a DataFrame where each
    column a (distance, probability);
    row, a runtime sample.
    """
    scheme = 'frugal'
    dc: dict[tuple[int, float], tuple[int, ...]] = {}
    backend_options = {} if circuit_level_backend is None else {'circuit_level_backend': circuit_level_backend}
    for d in ds:
        _, commit_height, buffer_height = get_heights(
            d,
            n,
            scheme,
            get_commit_height=get_commit_height,
            get_buffer_height=get_buffer_height,
        )
        code = code_class(
            d,
            noise,
            scheme=scheme,
            window_height=None,
            commit_height=commit_height,
            buffer_height=buffer_height,
            **backend_options,
        )
        frugal: Frugal = code.SCHEME # type: ignore
        decoder = Snowflake(code, **kwargs_for_Snowflake)
        for noise_level in noise_levels:
            if print_progress:
                print("\r")
                print(f"(d, p) = ({d}, {noise_level})")
            frugal.run(
                decoder,
                noise_level,
                n,
                time_only=time_only,
                print_progress=print_progress=='fine',
            )
            dc[d, noise_level] = tuple(frugal.step_counts)
    data = DataFrame(dc).sort_index(axis=1)
    data.columns.set_names(['d', 'p'], inplace=True)
    return data
