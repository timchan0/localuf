"""Emulate logical success/failure to deduce accuracy thresholds.

Available functions:

* monte_carlo
* monte_carlo_pymatching
* monte_carlo_special
* subset_sample
"""

from collections.abc import Callable, Mapping
import itertools
from typing import Sequence, Type

import numpy as np
import pandas as pd
from pandas import DataFrame, MultiIndex

from localuf.sim._height_calculator import get_heights
from localuf.type_aliases import CircuitLevelBackend, NoiseModel, DecodingScheme, Parametrization, FloatSequence, IntSequence
from localuf._base_classes import Code, Decoder
from localuf.decoders import MWPM


def monte_carlo(
        sample_counts: Mapping[int, Sequence[tuple[float, int]]],
        code_class: Callable[..., Code],
        decoder_class: Type[Decoder],
        noise: NoiseModel,
        scheme: DecodingScheme = 'batch',
        get_commit_height: Callable[[int], int] | None = None,
        get_buffer_height: Callable[[int], int] | None = None,
        parametrization: Parametrization = 'balanced',
        demolition: bool = False,
        monolingual: bool = False,
        _merge_redundant_edges: bool = True,
        *,
        circuit_level_backend: CircuitLevelBackend | None = None,
        **kwargs_for_decoder_class,
):
    """Make threshold data for any decoder.
    
    :param sample_counts: A mapping from code distances to sequences of (noise level, sample count) pairs.
        If ``scheme`` is 'global batch',
        each sample count must be the same for all noise levels of a given distance.
        For a more detailed definition of 'sample', see ``_schemes.Scheme.run``.
    :param code_class: A code class or factory that accepts the distance, noise model,
        and code options and returns a ``Code`` instance. Use
        ``functools.partial(localuf.Surface, rotated=True)`` for the rotated surface code.
    :param decoder_class: The class of the decoder;
        available decoders are listed in ``localuf.decoders``.
    :param noise: The noise model.
    :param scheme: The decoding scheme; either 'batch', 'global batch', 'forward' or 'frugal'.
        In global batch scheme, the decoding graph is ``d*n`` layers tall i.e.
        as tall as the (entire) decoding graph would be in forward scheme with commit height ``d``.
    :param get_commit_height: A function with input ``d`` that outputs commit height
        e.g. ``lambda d: 2*(d//2)``.
        If ``None``, commit height is ``d`` for forward scheme and ``1`` for frugal scheme.
        Affects only forward and frugal decoding schemes.
    :param get_buffer_height: A function with input ``d`` that outputs buffer height.
        If ``None``, buffer height is ``d`` for forward scheme and ``2*(d//2)`` for frugal scheme.
        Affects only forward and frugal decoding schemes.
    :param parametrization: defines relative fault probabilities of
        1- and 2-qubit gates, and prep/measurement.
        Affects only circuit-level noise.
    :param demolition: whether measurement destroys the ancilla qubit state
        which hence needs to be initialized for next measurement cycle.
        Affects only circuit-level noise.
    :param monolingual: whether can prep/measure in only Z basis
        hence X-basis prep/measurement needs Hadamard gates.
        Affects only circuit-level noise.
    :param _merge_redundant_edges: whether to merge redundant boundary edges.
        Affects only circuit-level noise.
    :param circuit_level_backend: circuit-level backend passed to ``code_class`` when specified.
    :param kwargs_for_decoder_class: are for ``decoder_class``.
    
    :return df: A DataFrame with one column per (distance, probability). Rows 'm'
        and 'n' report logical failures and the normalisation returned by the scheme.
        For code capacity, 'n' is the number of shots. For phenomenological or
        circuit-level noise, it is the number of noisy layers divided by distance.
    """
    dc: dict[tuple[int, float], tuple[int, int | float]] = {}
    backend_options = {} if circuit_level_backend is None else {'circuit_level_backend': circuit_level_backend}
    for d, counts in sample_counts.items():
        window_height, commit_height, buffer_height = get_heights(
            d,
            counts[0][1],
            scheme,
            get_commit_height,
            get_buffer_height,
        )
        code = code_class(
            d,
            noise,
            scheme=scheme,
            window_height=window_height,
            commit_height=commit_height,
            buffer_height=buffer_height,
            parametrization=parametrization,
            demolition=demolition,
            monolingual=monolingual,
            _merge_redundant_edges=_merge_redundant_edges,
            **backend_options,
        )
        decoder = decoder_class(code, **kwargs_for_decoder_class)
        for noise_level, n in counts:
            dc[d, noise_level] = code.SCHEME.run(decoder, noise_level, n)
    df = DataFrame(dc, index=('m', 'n'))
    df.columns.set_names(['d', 'p'], inplace=True)
    return df


def monte_carlo_results_to_sample_counts(results: DataFrame):
    """Convert ``monte_carlo`` output to its first input.
    
    Use this when row 'n' contains the requested sample counts. For streaming
    schemes, retain the original sample counts to repeat the simulation because
    the returned slenderness includes extra noisy layers.
    """
    sample_counts: dict[int, list[tuple[float, int]]] = {}
    for (d, noise_level), (_, n) in results.items(): # type: ignore
        sample_counts.setdefault(d, []).append((noise_level, int(n)))
    return sample_counts


def monte_carlo_pymatching(
        ds: Sequence[int],
        noise_levels: FloatSequence,
        ns: int | IntSequence,
        code_class: Callable[..., Code],
        noise: NoiseModel,
        **kwargs_for_code_class,
):
    """Make threshold data for PyMatching decoder.
    
    
    :param ds: code distances.
    :param noise_levels: noise levels to simulate at each distance.
    :param ns: sample count for every noise level, or one count per noise level.
    :param code_class: same as for ``monte_carlo``.
    :param noise: same as for ``monte_carlo``.
    :param kwargs_for_code_class: for ``code_class``.
    
    :return df: A DataFrame with one column per (distance, probability).
        Rows 'm' and 'n' report logical failures and shots.
    """
    ns = _sample_counts_by_noise_level(ns, noise_levels)
    mi = MultiIndex.from_product([list(ds), list(noise_levels)], names=['d', 'p'])
    df = DataFrame(columns=mi)
    for d in ds:
        code = code_class(
            d=d,
            noise=noise,
            **kwargs_for_code_class,
        )
        decoder = MWPM(code)
        dc: dict[float, tuple[int, int]] = {}
        for noise_level, n in zip(noise_levels, ns):
            matching = decoder.get_matching(noise_level)
            m = 0
            for _ in itertools.repeat(None, n):  # TODO: use `decode_batch`
                error, syndrome = matching.add_noise() # type: ignore
                correction = matching.decode(syndrome)
                m += not np.array_equal(error, correction) # type: ignore
            dc[noise_level] = (m, n)
        df[d] = DataFrame(dc, index=('m', 'n'))
    return df

def monte_carlo_special(
        ds: Sequence[int],
        noise_levels: FloatSequence,
        ns: int | IntSequence,
        code_class: Callable[..., Code],
        decoder_class: Type[Decoder],
        parametrization: Parametrization = 'balanced',
        demolition: bool = False,
        monolingual: bool = False,
        _merge_redundant_edges: bool = True,
        *,
        circuit_level_backend: CircuitLevelBackend | None = None,
        **kwargs_for_decoder_class,
):
    """Simulate circuit-level noise with a decoder built for phenomenological noise.

    :param ds: code distances.
    :param noise_levels: noise levels to simulate at each distance.
    :param ns: sample count for every noise level, or one count per noise level.
    :param code_class: a code class or factory that accepts both noise models
        and produces codes with compatible decoding graph coordinates.
    :param decoder_class: decoder class.
    
    :param circuit_level_backend: circuit-level backend passed to ``code_class`` when specified.

    :return df: Same format as ``monte_carlo``.
    """
    ns = _sample_counts_by_noise_level(ns, noise_levels)
    mi = MultiIndex.from_product([list(ds), list(noise_levels)], names=['d', 'p'])
    df = DataFrame(columns=mi)
    backend_options = {} if circuit_level_backend is None else {'circuit_level_backend': circuit_level_backend}
    for d in ds:
        code = code_class(
            d,
            noise='circuit-level',
            parametrization=parametrization,
            demolition=demolition,
            monolingual=monolingual,
            _merge_redundant_edges=_merge_redundant_edges,
            **backend_options,
        )
        decoder = decoder_class(
            code_class(d, noise='phenomenological'),
            **kwargs_for_decoder_class,
        )
        dc = {noise_level: code.SCHEME.run(
            decoder, noise_level, n) for noise_level, n in zip(noise_levels, ns)}
        df[d] = DataFrame(dc, index=('m', 'n'))
    return df

def subset_sample(
        ds: Sequence[int],
        noise_level: float,
        n: int,
        code_class: Callable[..., Code],
        decoder_class: Type[Decoder],
        noise: NoiseModel,
        parametrization: Parametrization = 'balanced',
        tol: float = 5e-1,
        *,
        circuit_level_backend: CircuitLevelBackend | None = None,
):
    """Make threshold data for any decoder using subset sampling.

    :param circuit_level_backend: use ``'legacy'`` for circuit-level subset sampling.

    :return df: A DataFrame indexed by (distance, error weight), with columns:
        1. 'subset prob' probability of error of that weight, given distance.
        2. 'survival prob' complement of cumulative sum of 'subset prob'.
        3. 'm' failure count.
        4. 'n' shot count.
    """
    ls = []
    backend_options = {} if circuit_level_backend is None else {'circuit_level_backend': circuit_level_backend}
    for d in ds:
        code = code_class(
            d,
            noise=noise,
            parametrization=parametrization,
            **backend_options,
        )
        decoder = decoder_class(code)
        ls.append(decoder.subset_sample(noise_level, n, tol=tol))
    df = pd.concat(ls, keys=ds, names=['d'])
    return df


def _sample_counts_by_noise_level(ns: int | IntSequence, noise_levels: FloatSequence) -> IntSequence:
    if isinstance(ns, int):
        return [ns] * len(noise_levels)
    if len(ns) != len(noise_levels):
        raise ValueError('Sequence ns must have same length as noise_levels')
    return ns
