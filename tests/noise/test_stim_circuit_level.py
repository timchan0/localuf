import builtins
import random

import pytest
import stim

from localuf import Surface, sim
from localuf.decoders import Actis, Macar, MWPM, Snowflake, UF
from localuf.noise import CircuitLevel
from localuf.noise import _stim


@pytest.fixture(scope='module')
def lightstim():
    pytest.importorskip('lightstim')


@pytest.fixture(
    params=[(False, False), (True, False), (False, True), (True, True)],
    ids=['native', 'demolition', 'monolingual', 'demolition-monolingual'],
)
def circuit_options(request):
    demolition, monolingual = request.param
    return dict(demolition=demolition, monolingual=monolingual)


@pytest.mark.parametrize('scheme', ['batch', 'global batch', 'forward', 'frugal'])
def test_lightstim_is_required_only_for_stim_backend(monkeypatch, scheme):
    import_module = builtins.__import__

    def without_lightstim(name, *args, **kwargs):
        if name.startswith('lightstim.'):
            raise ModuleNotFoundError('No module named lightstim', name='lightstim')
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_lightstim)
    with pytest.raises(ImportError, match='requires LightStim'):
        Surface(3, 'circuit-level', scheme=scheme)
    legacy = Surface(
        3, 'circuit-level', scheme=scheme, circuit_level_backend='legacy', demolition=True, monolingual=True,
    )
    assert isinstance(legacy.NOISE, CircuitLevel)


def test_global_batch_uses_finite_z_memory(lightstim, monkeypatch):
    d, n, p = 3, 2, 0.002
    height = d * n
    code = Surface(d, 'circuit-level', scheme='global batch', window_height=height)
    batch = Surface(d, 'circuit-level', window_height=height)
    assert isinstance(code.NOISE, _stim.StimCircuitLevel)
    assert code.EDGES == batch.EDGES
    assert code.NOISE.get_edge_weights(p) == batch.NOISE.get_edge_weights(p)

    crossings = {
        ((0, j, t), (0, j+1, t)) for t in (0, height-1) for j in range(-1, d-1)
    }
    assert crossings <= set(code.EDGES)
    assert code.SCHEME.get_logical_error(crossings) == 2
    monkeypatch.setattr(_stim.random, 'random', random.Random(5).random)
    assert code.SCHEME.run(UF(code), p, n)[1] == n


def test_legacy_west_boundary_retains_published_probability():
    code = Surface(3, 'circuit-level', scheme='frugal', circuit_level_backend='legacy')
    edge = ((1, -1, 0), (1, 0, 0))
    probability, _ = code.NOISE.get_edge_weights(0.001)[edge]
    assert probability == pytest.approx(0.0031910508015495034)


def test_unmerged_boundary_edges_require_legacy():
    options = dict(scheme='frugal', _merge_redundant_edges=False)
    code = Surface(3, 'circuit-level', **options)
    assert isinstance(code.NOISE, CircuitLevel)
    with pytest.raises(ValueError, match='require the legacy backend'):
        Surface(3, 'circuit-level', circuit_level_backend='stim', **options)


@pytest.mark.parametrize(('distance', 'heights', 'message'), [
    (3, {'commit_height': 2}, 'commit_height=1'),
    (3, {'buffer_height': 0}, 'at least 2'),
    (1, {'buffer_height': 2}, 'at least 2'),
])
def test_stim_window_validation(distance, heights, message):
    with pytest.raises(ValueError, match=message):
        Surface(distance, 'circuit-level', scheme='frugal', **heights)


def test_z_memory_schedule(lightstim, monkeypatch, circuit_options):
    reference = _stim._build_memory_circuit(3)
    finish = _stim._finish_memory_circuit
    annotated = []

    def capture(circuit, final_coords, **options):
        annotated.append(circuit.flattened())
        return finish(circuit, final_coords, **options)

    monkeypatch.setattr(_stim, '_finish_memory_circuit', capture)
    clean = _stim._build_memory_circuit(3, **circuit_options)
    moments = [[]]
    for instruction in clean:
        if instruction.name == 'TICK':
            moments.append([])
        elif instruction.name not in ('DETECTOR', 'QUBIT_COORDS', 'OBSERVABLE_INCLUDE'):
            moments[-1].append(instruction.name)
    demolition = circuit_options['demolition']
    monolingual = circuit_options['monolingual']
    reset, readout, fused = (['R'], ['M'], ['MR']) if monolingual else (['RX', 'R'], ['MX', 'M'], ['MRX', 'MR'])
    cnot_layers = [['CX']] * 4
    ancilla_body = [['H']] + cnot_layers + [['H']] if monolingual else cnot_layers
    steady_round = ancilla_body + ([readout, reset] if demolition else [fused])
    assert moments == [['R'], reset] + steady_round * 4 + ancilla_body + [readout, ['M']]

    def gate_targets(circuit, names):
        return [
            target for instruction in circuit if instruction.name in names
            for target in instruction.targets_copy()
        ]

    assert gate_targets(clean, {'M', 'MX', 'MR', 'MRX'}) == gate_targets(reference, {'M', 'MX', 'MR', 'MRX'})
    assert gate_targets(clean, {'CX'}) == gate_targets(reference, {'CX'})
    if monolingual:
        x_ancillas = next(instruction.targets_copy() for instruction in reference if instruction.name == 'RX')
        assert gate_targets(clean, {'H'}) == x_ancillas * 10

    def record_targets(circuit):
        return [
            instruction.targets_copy() for instruction in circuit
            if instruction.name in ('DETECTOR', 'OBSERVABLE_INCLUDE')
        ]

    assert clean.num_measurements == annotated[0].num_measurements
    assert record_targets(clean) == record_targets(annotated[0]) == record_targets(reference)
    assert clean.num_detectors == 36
    assert clean.num_observables == 1
    assert set(map(tuple, clean.get_detector_coordinates().values())) == {
        (x, y, t) for x in (0, 2, 4) for y in (1, 3) for t in range(1, 7)
    }
    assert not clean.compile_detector_sampler().sample(8, append_observables=True).any()


@pytest.mark.parametrize('d', range(2, 6))
@pytest.mark.parametrize('buffer_height', [1, 4])
def test_stim_window_topology(lightstim, d, buffer_height, circuit_options):
    kwargs = dict(scheme='frugal', buffer_height=buffer_height, **circuit_options)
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
def test_stim_weights_and_fresh_edges(lightstim, monkeypatch, parametrization, idle, readout, circuit_options):
    p = 0.002
    code = Surface(3, 'circuit-level', scheme='frugal', parametrization=parametrization, **circuit_options)
    noise = code.NOISE
    demolition = circuit_options['demolition']
    noisy = _stim._noisy_memory_circuit(noise._clean_circuit, parametrization, p, demolition=demolition)
    probabilities = _stim._steady_edge_probabilities(noisy.detector_error_model(), code.D)
    expected_rates = {'DEPOLARIZE1': idle*p, 'DEPOLARIZE2': p, 'X_ERROR': readout*p}
    if not circuit_options['monolingual']:
        expected_rates['Z_ERROR'] = readout*p
    for name, probability in expected_rates.items():
        rates = [inst.gate_args_copy()[0] for inst in noisy if inst.name == name]
        assert rates and rates == pytest.approx([probability] * len(rates))

    reset_errors = {'R': 'X_ERROR', 'RX': 'Z_ERROR', 'MR': 'X_ERROR', 'MRX': 'Z_ERROR'}
    for gate, following in zip(noisy, noisy[1:]):
        if gate.name == 'H':
            assert following.name == 'DEPOLARIZE1'
            # LightStim combines the Hadamard and idle channels from the same moment.
            assert sorted(target.value for target in following.targets_copy()) == list(range(noisy.num_qubits))
        if gate.name in reset_errors:
            if demolition and gate.tag != 'noiseless':
                assert following.name == reset_errors[gate.name]
                assert following.targets_copy() == gate.targets_copy()
            else:
                assert following.name != reset_errors[gate.name]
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


def test_circuit_options_add_expected_edge_faults(lightstim, circuit_options):
    p = 0.002
    idle_flip = 8/15 * p
    reset_flip = 8/15 * p
    reference = Surface(3, 'circuit-level', scheme='frugal').NOISE.get_edge_weights(p)
    weights = Surface(3, 'circuit-level', scheme='frugal', **circuit_options).NOISE.get_edge_weights(p)

    horizontal = ((1, 0, 0), (1, 1, 0))
    vertical = ((1, 0, 0), (1, 0, 1))
    demolition = circuit_options['demolition']
    hadamard_layers = 2 * circuit_options['monolingual']
    expected_horizontal = (
        1 - (1 - 2*reference[horizontal][0]) * (1 - 2*idle_flip)**(demolition + hadamard_layers)
    ) / 2
    expected_vertical = (
        1 - (1 - 2*reference[vertical][0]) * (1 - 2*idle_flip)**hadamard_layers * (1 - 2*reset_flip)**demolition
    ) / 2
    assert weights[horizontal][0] == pytest.approx(expected_horizontal)
    assert weights[vertical][0] == pytest.approx(expected_vertical)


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
def test_frugal_runs_with_stim(lightstim, monkeypatch, schedule, circuit_options):
    monkeypatch.setattr(_stim.random, 'random', random.Random(5).random)
    code = Surface(3, 'circuit-level', scheme='frugal', circuit_level_backend='stim', **circuit_options)
    decoder = Snowflake(code, schedule=schedule)
    assert code.SCHEME.run(decoder, 0, 1) == (0, 3)
    _, slenderness = code.SCHEME.run(decoder, 0.02, 5)
    assert slenderness == 7
    assert any(code.SCHEME.step_counts)
    assert not decoder.syndrome


@pytest.mark.parametrize(('d', 'height'), [(2, 1), (3, 2), (3, 5)])
@pytest.mark.parametrize('merge_boundaries', [False, True])
def test_batch_uses_finite_z_memory(lightstim, monkeypatch, d, height, merge_boundaries):
    options = dict(window_height=height, merge_equivalent_boundary_nodes=merge_boundaries)
    code = Surface(d, 'circuit-level', **options)
    legacy = Surface(d, 'circuit-level', circuit_level_backend='legacy', **options)
    assert isinstance(code.NOISE, _stim.StimCircuitLevel)
    assert set(code.EDGES) == set(legacy.EDGES)
    assert set(code.BOUNDARY_NODES) == set(legacy.BOUNDARY_NODES)
    assert code.DETECTOR_COUNT == d * (d - 1) * height

    clean = code.NOISE._clean_circuit
    assert sum(inst.name == 'CX' for inst in clean) == 4 * (height - 1)
    assert clean.num_measurements == 2*d*(d-1)*(height-1) + code.DATA_QUBIT_COUNT
    assert clean.num_detectors == code.DETECTOR_COUNT
    assert clean.num_observables == 1
    assert not clean.compile_detector_sampler().sample(4, append_observables=True).any()

    p = 0.002
    weights = code.NOISE.get_edge_weights(p)
    assert weights.keys() == set(code.EDGES)
    if height == 1:
        assert [probability for probability, _ in weights.values()] == pytest.approx([8/15*p] * code.N_EDGES)
    else:
        # The last destructive readout has a different error rate from a bulk round.
        last_edge = ((1, 0, height-1), (1, 1, height-1))
        mid_edge = ((1, 0, height-2), (1, 1, height-2))
        assert weights[last_edge][0] != pytest.approx(weights[mid_edge][0])
    monkeypatch.setattr(_stim.random, 'random', lambda: 0)
    assert code.make_error(p) == set(code.EDGES)


@pytest.mark.parametrize(('commit_height', 'buffer_height'), [(1, 0), (2, 1), (2, 5)])
def test_forward_uses_steady_state_layers(lightstim, monkeypatch, commit_height, buffer_height):
    options = dict(scheme='forward', commit_height=commit_height, buffer_height=buffer_height)
    code = Surface(3, 'circuit-level', **options)
    legacy = Surface(3, 'circuit-level', circuit_level_backend='legacy', **options)
    frugal = Surface(3, 'circuit-level', scheme='frugal')
    assert isinstance(code.NOISE, _stim.StimCircuitLevel)
    assert set(code.EDGES) == set(legacy.EDGES)
    assert set(code.SCHEME._COMMIT_EDGES) == set(legacy.SCHEME._COMMIT_EDGES)

    p = 0.002
    weights = code.NOISE.get_edge_weights(p)
    steady_weights = frugal.NOISE.get_edge_weights(p)
    for edge, weight in weights.items():
        base_edge = code.raise_edge(edge, -min(u[-1] for u in edge))
        assert weight == steady_weights[base_edge]

    monkeypatch.setattr(_stim.random, 'random', lambda: 0)
    fresh = {edge for edge in code.EDGES if min(u[-1] for u in edge) >= buffer_height}
    assert code.make_error(p) == fresh
    assert code.make_error(p, exclude_future_boundary=True) == {
        edge for edge in fresh if all(u[-1] < code.SCHEME.WINDOW_HEIGHT for u in edge)
    }


@pytest.mark.parametrize(('scheme', 'decoder_class'), [('batch', Actis), ('batch', MWPM), ('forward', Macar), ('forward', MWPM)])
def test_batch_and_forward_decode_with_stim(lightstim, monkeypatch, scheme, decoder_class):
    monkeypatch.setattr(_stim.random, 'random', random.Random(5).random)
    code = Surface(3, 'circuit-level', scheme=scheme, demolition=True, monolingual=True)
    decoder = decoder_class(code)
    p = 0.015
    if isinstance(decoder, MWPM):
        decoder.set_noise_level(p)
    _, slenderness = code.SCHEME.run(decoder, p, 2)
    assert slenderness == (2 if scheme == 'batch' else 4)


def test_batch_subset_sampling_requires_legacy(lightstim):
    with pytest.raises(NotImplementedError, match="requires circuit_level_backend='legacy'"):
        sim.accuracy.subset_sample([3], 0.001, 1, Surface, UF, 'circuit-level')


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
        {3: [(0, 1)]}, RequestedBackendSurface, Snowflake, 'circuit-level',
        scheme='frugal', demolition=True, monolingual=True, **options,
    )
    assert tuple(result[3, 0]) == (0, 3)
