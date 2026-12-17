import builtins
import random

import pytest
import stim

from localuf import Surface, sim
from localuf.decoders import Snowflake
from localuf.noise import CircuitLevel
from localuf.noise import _stim


@pytest.fixture(scope='module')
def lightstim():
    pytest.importorskip('lightstim')


def test_lightstim_is_required_only_for_stim_backend(monkeypatch):
    import_module = builtins.__import__

    def without_lightstim(name, *args, **kwargs):
        if name.startswith('lightstim.'):
            raise ModuleNotFoundError('No module named lightstim', name='lightstim')
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_lightstim)
    with pytest.raises(ImportError, match='requires LightStim'):
        Surface(3, 'circuit-level', scheme='frugal')
    legacy = Surface(3, 'circuit-level', scheme='frugal', circuit_level_backend='legacy')
    assert isinstance(legacy.NOISE, CircuitLevel)
    assert Snowflake(legacy).CODE is legacy
    assert isinstance(Surface(3, 'circuit-level').NOISE, CircuitLevel)


def test_legacy_west_boundary_retains_published_probability():
    code = Surface(3, 'circuit-level', scheme='frugal', circuit_level_backend='legacy')
    edge = ((1, -1, 0), (1, 0, 0))
    probability, _ = code.NOISE.get_edge_weights(0.001)[edge]
    assert probability == pytest.approx(0.0031910508015495034)


@pytest.mark.parametrize('legacy_option', [
    {'demolition': True}, {'monolingual': True}, {'_merge_redundant_edges': False},
])
def test_legacy_options_select_legacy_backend(legacy_option):
    code = Surface(3, 'circuit-level', scheme='frugal', **legacy_option)
    assert isinstance(code.NOISE, CircuitLevel)
    with pytest.raises(ValueError, match='require the legacy backend'):
        Surface(3, 'circuit-level', scheme='frugal', circuit_level_backend='stim', **legacy_option)


@pytest.mark.parametrize(('distance', 'heights', 'message'), [
    (3, {'commit_height': 2}, 'commit_height=1'),
    (3, {'buffer_height': 0}, 'at least 2'),
    (1, {'buffer_height': 2}, 'at least 2'),
])
def test_stim_window_validation(distance, heights, message):
    with pytest.raises(ValueError, match=message):
        Surface(distance, 'circuit-level', scheme='frugal', **heights)


def test_five_step_z_memory(lightstim, monkeypatch):
    finish = _stim._finish_memory_circuit
    annotated = []

    def capture(circuit, final_coords):
        annotated.append(circuit.flattened())
        return finish(circuit, final_coords)

    monkeypatch.setattr(_stim, '_finish_memory_circuit', capture)
    clean = _stim._build_memory_circuit(3)
    moments = [[]]
    for instruction in clean:
        if instruction.name == 'TICK':
            moments.append([])
        elif instruction.name not in ('DETECTOR', 'QUBIT_COORDS', 'OBSERVABLE_INCLUDE'):
            moments[-1].append(instruction.name)
    one_round = [['CX']] * 4 + [['MRX', 'MR']]
    assert moments == [['R'], ['RX', 'R']] + one_round * 4 + [['CX']] * 4 + [['MX', 'M'], ['M']]

    def record_targets(circuit):
        return [
            instruction.targets_copy() for instruction in circuit
            if instruction.name in ('DETECTOR', 'OBSERVABLE_INCLUDE')
        ]

    assert clean.num_measurements == annotated[0].num_measurements
    assert record_targets(clean) == record_targets(annotated[0])
    assert clean.num_detectors == 36
    assert clean.num_observables == 1
    assert set(map(tuple, clean.get_detector_coordinates().values())) == {
        (x, y, t) for x in (0, 2, 4) for y in (1, 3) for t in range(1, 7)
    }
    assert not clean.compile_detector_sampler().sample(8, append_observables=True).any()


@pytest.mark.parametrize('d', range(2, 6))
@pytest.mark.parametrize('buffer_height', [1, 4])
def test_stim_window_topology(lightstim, d, buffer_height):
    kwargs = dict(scheme='frugal', buffer_height=buffer_height)
    code = Surface(d, 'circuit-level', **kwargs)
    legacy = Surface(d, 'circuit-level', circuit_level_backend='legacy', **kwargs)
    assert isinstance(code.NOISE, _stim.StimCircuitLevel)
    assert code.N_EDGES == legacy.N_EDGES
    assert set(code.EDGES) == set(legacy.EDGES)
    assert set(code.BOUNDARY_NODES) == set(legacy.BOUNDARY_NODES)
    assert Snowflake(code).EDGES.keys() == Snowflake(legacy).EDGES.keys()


@pytest.mark.parametrize(('parametrization', 'idle', 'readout'), [
    ('standard', 1, 1), ('balanced', 0.8, 8/15), ('ion trap', 0.001, 0.01),
])
def test_stim_weights_and_fresh_edges(lightstim, monkeypatch, parametrization, idle, readout):
    p = 0.002
    code = Surface(3, 'circuit-level', scheme='frugal', parametrization=parametrization)
    noise = code.NOISE
    noisy = _stim._noisy_memory_circuit(noise._clean_circuit, parametrization, p)
    probabilities = _stim._steady_edge_probabilities(noisy.detector_error_model(), code.D)
    expected_rates = {'DEPOLARIZE1': idle*p, 'DEPOLARIZE2': p, 'X_ERROR': readout*p, 'Z_ERROR': readout*p}
    for name, probability in expected_rates.items():
        rates = [inst.gate_args_copy()[0] for inst in noisy if inst.name == name]
        assert rates and rates == pytest.approx([probability] * len(rates))
    assert len(noisy.shortest_graphlike_error()) == code.D

    weights = noise.get_edge_weights(p)
    assert weights.keys() == set(code.EDGES)
    for edge, (probability, weight) in weights.items():
        base = code.raise_edge(edge, -min(node[-1] for node in edge))
        assert probability == probabilities[base]
        assert weight == noise.log_odds_of_no_flip(probability)

    monkeypatch.setattr(_stim.random, 'random', lambda: 0)
    h = code.SCHEME.WINDOW_HEIGHT
    fresh = {edge for edge in code.EDGES if min(node[-1] for node in edge) == h - 1}
    assert code.make_error(p) == fresh
    assert code.make_error(p, exclude_future_boundary=True) == {
        edge for edge in fresh if all(node[-1] < h for node in edge)
    }
    assert code.make_error(0) == set()


def test_distance_two_boundary_mechanisms_combine_by_parity():
    dem = stim.DetectorErrorModel()
    for t in range(1, 7):
        for i in range(2):
            dem.append('detector', [2*i, 1, t], [stim.target_relative_detector_id(2*(t-1) + i)])
    for t in (2, 3):
        detector = stim.target_relative_detector_id(2*(t-1))
        dem.append('error', 0.1, [detector, stim.target_logical_observable_id(0)])
        dem.append('error', 0.2, [detector, stim.target_logical_observable_id(0)])
        dem.append('error', 0.3, [detector])

    assert _stim._steady_edge_probabilities(dem, 2) == pytest.approx({
        ((0, -1, 0), (0, 0, 0)): 0.26,
        ((0, 0, 0), (0, 1, 0)): 0.3,
    })


@pytest.mark.parametrize('schedule', ['1:1', '2:1'])
def test_frugal_runs_with_stim(lightstim, monkeypatch, schedule):
    monkeypatch.setattr(_stim.random, 'random', random.Random(5).random)
    code = Surface(3, 'circuit-level', scheme='frugal')
    decoder = Snowflake(code, schedule=schedule)
    assert code.SCHEME.run(decoder, 0, 1) == (0, 3)
    _, slenderness = code.SCHEME.run(decoder, 0.02, 5)
    assert slenderness == 7
    assert any(code.SCHEME.step_counts)
    assert not decoder.syndrome


@pytest.mark.parametrize('backend', ['legacy', 'stim'])
def test_simulation_helpers_select_backend(backend, request):
    if backend == 'stim':
        request.getfixturevalue('lightstim')

    class RequestedBackendSurface(Surface):
        def __init__(self, *args, circuit_level_backend, **kwargs):
            assert circuit_level_backend == backend
            super().__init__(*args, circuit_level_backend=circuit_level_backend, **kwargs)

    args = ([3], [0], 1, RequestedBackendSurface, 'circuit-level')
    options = {'circuit_level_backend': backend}
    assert sim.runtime.frugal(*args, **options).loc[0, (3, 0)] == 0
    assert sim.latency.frugal(*args, **options).loc[0, (3, 0)] == 0
    result = sim.accuracy.monte_carlo(
        {3: [(0, 1)]}, RequestedBackendSurface, Snowflake, 'circuit-level', scheme='frugal', **options,
    )
    assert tuple(result[3, 0]) == (0, 3)
