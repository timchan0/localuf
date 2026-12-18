import builtins
from functools import partial
import random

import numpy as np
import pytest
import stim

from localuf import Surface, sim
from localuf.decoders import Actis, Macar, MWPM, Snowflake, UF
from localuf.decoders.snowflake.constants import RESET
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


def test_stim_batched_draws_match_single_round_draws(lightstim, monkeypatch):
    code = Surface(3, 'circuit-level', 'forward', commit_height=2, rotated=True)
    noise = code.NOISE
    probabilities = {noise._base_edges[0]: 0.25, noise._base_edges[1]: 1.0}
    monkeypatch.setattr(noise, '_edge_probabilities', lambda _: probabilities)
    rng = np.random.default_rng(42)
    rounds = 2 * _stim._SAMPLE_BLOCK_SIZE + 1
    draws = iter(np.random.default_rng(42).random((rounds, len(noise._fresh_edges))).flat)
    monkeypatch.setattr(_stim.random, 'random', lambda: next(draws))
    monkeypatch.setattr(_stim.np.random, 'default_rng', lambda: rng)

    assert list(noise._sample_error_rounds(0.001, rounds)) == [
        noise.make_error(0.001) for _ in range(rounds)
    ]
    assert next(draws, None) is None


def test_frugal_batches_noisy_rounds_and_filters_final_readout(lightstim, monkeypatch):
    code = Surface(3, 'circuit-level', 'frugal', rotated=True)
    scheme = code.SCHEME
    decoder = Snowflake(code)
    h, p, n = scheme.WINDOW_HEIGHT, 0.001, 1
    noisy_count = h + (n+1)*code.D
    future_fault = next(e for e in code.NOISE._fresh_edges if any(v[-1] == h for v in e))
    sampled_rounds = []
    loaded_rounds = []
    original_load = scheme._load

    def sample_error_rounds(noise_level, rounds):
        assert (noise_level, rounds) == (p, noisy_count)
        for _ in range(rounds):
            sampled_rounds.append(future_fault)
            yield {future_fault}

    def load(error):
        loaded_rounds.append(error.copy())
        return original_load(error)

    with monkeypatch.context() as batched:
        batched.setattr(code.NOISE, '_sample_error_rounds', sample_error_rounds)
        batched.setattr(scheme, '_load', load)
        result = scheme.run(decoder, p, n, log_history='coarse', time_only='all')
        step_counts = scheme.step_counts.copy()
        assert decoder.history

    assert sampled_rounds == [future_fault] * noisy_count
    assert loaded_rounds == [{future_fault}] * (noisy_count-1) + [set()] * (2*h+1)

    # A custom single-round sampler follows the same timeline.
    monkeypatch.setattr(code.NOISE, 'make_error', lambda prob: {future_fault} if prob else set())
    assert scheme.run(decoder, p, n, time_only='all') == result
    assert scheme.step_counts == step_counts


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


@pytest.mark.parametrize(('options', 'message'), [
    ({'noise': 'phenomenological'}, 'requires circuit-level noise'),
    ({'circuit_level_backend': 'legacy'}, 'requires circuit-level noise'),
    ({'_merge_redundant_edges': False}, 'merged redundant boundary edges'),
    ({'d': 2}, 'odd distance'),
    ({'d': 4}, 'odd distance'),
])
def test_rotated_surface_validates_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        Surface(**({'d': 3, 'noise': 'circuit-level', 'rotated': True} | options))


def test_distance_three_rotated_window(lightstim):
    code = Surface(3, 'circuit-level', 'frugal', rotated=True)
    a, b, c, d = (1, 0, 0), (3, 0, 0), (0, 1, 0), (2, 1, 0)
    spatial_edges = {
        (c, a), (a, d), (d, b),
        ((1, -1, 0), a), ((3, -1, 0), b), (c, (0, 2, 0)), (d, (2, 2, 0)),
    }
    h = code.SCHEME.WINDOW_HEIGHT
    assert code.ROTATED and code.DATA_QUBIT_COUNT == 9
    assert 'rotated=True' in repr(code)
    assert {v for v in code.DETECTORS if v[-1] == 0} == {a, b, c, d}
    assert set(code.NODES) == {
        code.raise_node(v, t) for t in range(h) for e in spatial_edges for v in e
    } | {code.raise_node(v, h) for v in (a, b, c, d)}
    assert {e for e in code.EDGES if e[0][-1] == e[1][-1]} == {
        code.raise_edge(e, t) for t in range(h) for e in spatial_edges
    }
    assert ((0, 1, 1), (2, 1, 0)) in code.EDGES  # Time-diagonal hook.
    assert len({code.index_to_id(v) for v in code.NODES}) == len(code.NODES)


@pytest.mark.parametrize('height', [1, 5])
def test_rotated_finite_memory(lightstim, height, circuit_options):
    d, p = 5, 0.001
    code = Surface(d, 'circuit-level', rotated=True, window_height=height, **circuit_options)
    clean = code.NOISE._clean_circuit
    assert clean.num_detectors == height * (d**2-1)//2
    assert not clean.compile_detector_sampler().sample(2, append_observables=True).any()
    noisy = _stim._noisy_memory_circuit(clean, 'balanced', p, demolition=circuit_options['demolition'])
    assert len(noisy.shortest_graphlike_error()) == d

    dem = noisy.detector_error_model().flattened()
    coords = dem.get_detector_coordinates()
    by_signature = {}
    for instruction in dem:
        if instruction.type != 'error':
            continue
        targets = instruction.targets_copy()
        detectors = frozenset(
            (int(x)//2, int(y)//2 - 1, int(t) - 1)
            for target in targets if target.is_relative_detector_id()
            for x, y, t in (coords[target.val],)
        )
        flips = any(target.is_logical_observable_id() for target in targets)
        by_signature[detectors, flips] = instruction.args_copy()[0]
    assert {
        (frozenset(code.get_syndrome({e})), bool(code.get_logical_error({e}))): probability
        for e, (probability, _) in code.NOISE.get_edge_weights(p).items()
    } == pytest.approx(by_signature)


@pytest.mark.parametrize('d', [3, 5])
def test_rotated_snowflake_processors_and_pointers(lightstim, d):
    code = Surface(d, 'circuit-level', 'frugal', rotated=True)
    decoder = Snowflake(code)
    h = code.SCHEME.WINDOW_HEIGHT
    assert decoder.NODES.keys() == {v for v in code.NODES if v[-1] < h}
    assert decoder.EDGES.keys() == {e for e in code.EDGES if all(v[-1] < h for v in e)}
    assert {node.ID for node in decoder.NODES.values()} == set(range(len(decoder.NODES)))
    assert max(decoder.NODES[v].ID for v in decoder.NODES if code.is_boundary(v)) < min(
        decoder.NODES[v].ID for v in code.DETECTORS
    )
    for v, node in decoder.NODES.items():
        assert {edge for edge, _ in node.NEIGHBORS.values()} == code.INCIDENT_EDGES[v] & decoder.EDGES.keys()
        for pointer, (edge, endpoint) in node.NEIGHBORS.items():
            neighbor = edge[endpoint]
            assert edge[1-endpoint] == v
            assert ('D' in pointer) == (neighbor[-1] < v[-1])
        if v[-1] > 0:
            below = decoder.NODES[code.raise_node(v, -1)]
            assert node.ID < below.ID == decoder.id_below(node.ID)

    labels = decoder._labels()
    node_labels = decoder._labels(show_global=False)
    assert {v for v in labels if labels[v] != node_labels[v]} == {(1, -1, h-1)}


@pytest.mark.parametrize('eager_unroot', [False, True])
def test_rotated_downward_hook_unroots_after_drop(lightstim, eager_unroot):
    code = Surface(3, 'circuit-level', 'frugal', rotated=True)
    decoder = Snowflake(code, eager_unroot=eager_unroot)
    node = decoder.NODES[0, 1, 1]
    assert node.NEIGHBORS['SSD'][0] == ((0, 1, 1), (2, 1, 0))
    node.pointer = 'SSD'
    node.defect = True
    decoder.drop(set())
    bottom = decoder.NODES[0, 1, 0]
    assert bottom.pointer == 'SSD'
    assert 'SSD' not in bottom.NEIGHBORS
    if eager_unroot:
        bottom.FRIENDSHIP.find_broken_pointers()
        assert bottom.cid == RESET
    else:
        bottom.syncing()
        assert bottom.next_cid == RESET
    assert bottom.pointer == 'C'


@pytest.mark.parametrize(('schedule', 'eager_unroot'), [
    ('1:1', False), ('1:1', True), ('2:1', False), ('2:1', True),
])
def test_rotated_frugal_corrects_each_single_fresh_edge(lightstim, monkeypatch, schedule, eager_unroot):
    code = Surface(3, 'circuit-level', 'frugal', rotated=True)
    decoder = Snowflake(code, schedule=schedule, eager_unroot=eager_unroot)
    scheme = code.SCHEME
    for edge in code.NOISE._fresh_edges:
        scheme.reset()
        decoder.reset()
        injections = iter([{edge}])
        monkeypatch.setattr(code.NOISE, 'make_error', lambda _: next(injections, set()))
        for _ in range(3 * scheme.WINDOW_HEIGHT):
            scheme.advance(0.001, decoder)
            assert scheme.get_logical_error() == 0
        assert not (scheme.error or scheme.pairs.as_set or decoder.syndrome)


def test_rotated_snowflake_bitstrings(lightstim):
    code = Surface(3, 'circuit-level', 'frugal', rotated=True)
    decoder = Snowflake(code, _include_timelike_lowest_edges=False)
    h = code.SCHEME.WINDOW_HEIGHT
    expected = [{(3, 0, h-1), (1, 0, h-1)}]
    assert decoder._BITSTRING_CONVERTER.syndrome_vectors_to_sets(['1010']) == expected
    assert decoder._BITSTRING_CONVERTER.sets_to_syndrome_vectors(expected) == ['1010']
    from_vectors = decoder.generate_output(['1010']).copy()
    decoder.reset()
    assert decoder.generate_output(expected) == from_vectors
    assert {len(bits) for bits in from_vectors} == {12}


@pytest.mark.parametrize('scheme', ['batch', 'global batch', 'forward'])
def test_rotated_uf_simulation(lightstim, monkeypatch, scheme):
    code = Surface(3, 'circuit-level', scheme=scheme, rotated=True)
    monkeypatch.setattr(_stim.random, 'random', random.Random(5).random)
    assert code.SCHEME.run(UF(code), 0, 1)[0] == 0
    code.SCHEME.run(UF(code), 0.015, 1)
    if scheme == 'forward':
        assert set(code.SCHEME._COMMIT_EDGES) == {e for e in code.EDGES if min(e[0][-1], e[1][-1]) < code.D}
        monkeypatch.setattr(_stim.random, 'random', lambda: 0)
        assert code.make_error(0.001) == {e for e in code.EDGES if min(e[0][-1], e[1][-1]) >= code.D}


@pytest.mark.parametrize('merge_boundaries', [False, True])
def test_rotated_macar_batch(lightstim, merge_boundaries):
    code = Surface(5, 'circuit-level', rotated=True, merge_equivalent_boundary_nodes=merge_boundaries)
    decoder = Macar(code)
    for v, node in decoder.NODES.dc.items():
        assert {e for e, _ in node.NEIGHBORS.values()} == code.INCIDENT_EDGES[v]

    # This detector was disconnected from every boundary by the unrotated neighbor table.
    syndrome = {(0, 1, 0)}
    decoder.decode(syndrome)
    assert code.get_syndrome(decoder.correction) == syndrome
    assert decoder.NODES.labels().keys() == decoder.NODES.dc.keys()


def test_rotated_macar_forward(lightstim, monkeypatch):
    code = Surface(3, 'circuit-level', 'forward', rotated=True, commit_height=2, buffer_height=4)
    decoder = Macar(code)
    for edge in code.EDGES:
        syndrome = code.get_syndrome({edge})
        decoder.reset()
        decoder.decode(syndrome)
        assert code.get_syndrome(decoder.correction) == syndrome

    monkeypatch.setattr(_stim.random, 'random', random.Random(5).random)
    assert code.SCHEME.run(decoder, 0, 1)[0] == 0
    code.SCHEME.run(decoder, 0.015, 2)
    assert len(code.SCHEME.step_counts) == 2


def test_actis_rejects_rotated_surface(lightstim):
    code = Surface(3, 'circuit-level', rotated=True)
    with pytest.raises(ValueError, match='Actis is incompatible with the rotated surface code'):
        Actis(code)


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


def test_monte_carlo_accepts_rotated_code_factory(lightstim):
    class RotatedSnowflake(Snowflake):
        def __init__(self, code):
            assert code.ROTATED
            super().__init__(code)

    result = sim.accuracy.monte_carlo(
        {3: [(0, 1)]},
        code_class=partial(Surface, rotated=True),
        decoder_class=RotatedSnowflake,
        noise='circuit-level',
        scheme='frugal',
    )
    assert tuple(result[3, 0]) == (0, 3)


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
