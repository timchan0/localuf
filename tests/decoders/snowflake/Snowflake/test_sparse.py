import random

import pytest

from localuf import Repetition, Surface
from localuf.constants import Growth
from localuf.decoders import Snowflake
from localuf.decoders.snowflake.constants import Stage
from localuf.decoders.snowflake.main import _FullUnrooter


@pytest.fixture
def lightstim():
    pytest.importorskip('lightstim')


def _state(decoder):
    nodes = {
        v: (node.defect, node.active, node.cid, node.pointer, node.whole, node.grown, node.unrooted)
        for v, node in decoder.NODES.items()
    }
    return nodes, decoder.growth, decoder.correction, decoder.CODE.SCHEME.pairs.as_set


@pytest.mark.parametrize('rotated', [False, True])
@pytest.mark.parametrize('schedule', ['1:1', '2:1'])
@pytest.mark.parametrize('method', ['sheets', 'sparse'])
def test_optimised_method_matches_full_window(lightstim, monkeypatch, rotated, schedule, method):
    code_options = dict(noise='circuit-level', scheme='frugal', rotated=rotated)
    reference = Snowflake(Surface(3, **code_options), schedule=schedule, method='full')
    candidate = Snowflake(Surface(3, **code_options), schedule=schedule, method=method)
    code = reference.CODE
    h = code.SCHEME.WINDOW_HEIGHT

    def replay(faults, *, close=False):
        for decoder in (reference, candidate):
            decoder.reset()
            decoder.CODE.SCHEME.reset()
        with monkeypatch.context() as injected:
            for i, fault in enumerate(faults + [set()] * (2*h)):
                results = []
                for decoder in (reference, candidate):
                    code = decoder.CODE
                    scheme = code.SCHEME
                    injected.setattr(code.NOISE, 'make_error', lambda _: fault.copy())
                    steps = scheme.advance(0, decoder, exclude_future_boundary=close and i == len(faults)-1)
                    results.append((steps, scheme.get_logical_error(), _state(decoder), decoder._stage))
                assert results[0] == results[1]
        assert candidate._use_fast_window

    # These include singleton syndromes, time-diagonal hooks, and clusters
    # that grow over multiple rounds before their correction reaches the floor.
    for edge in code.NOISE._fresh_edges:
        replay([{edge}])

    with monkeypatch.context() as sampling:
        sampling.setattr(random, 'random', random.Random(372).random)
        faults = [code.make_error(0.015) for _ in range(120)]
    replay(faults, close=True)


def test_sparse_adds_edge_endpoints_only_when_fully_grown():
    code = Repetition(5, 'phenomenological', scheme='frugal')
    decoder = Snowflake(code, method='sparse')
    window = decoder._fast_window
    top = code.SCHEME.WINDOW_HEIGHT - 1
    sheets = decoder._edge_ring.sheets
    floor = sheets[0]
    decoder.decode({(1, top)})
    assert sheets[-1] is floor

    decoder.decode(set())
    grown_node = decoder.NODES[1, top - 1]
    half_grown = {decoder.EDGES[e] for e, _ in grown_node.NEIGHBORS.values()}
    assert half_grown
    assert {edge for edge in decoder.EDGES.values() if edge.growth is not Growth.UNGROWN} == half_grown
    assert all(edge.growth is Growth.HALF for edge in half_grown)
    assert window._nodes == {grown_node}

    decoder.decode(set())
    fully_grown = {code.raise_edge(edge.INDEX, -1) for edge in half_grown}
    assert {e for e, growth in decoder.growth.items() if growth is not Growth.UNGROWN} == fully_grown
    assert all(decoder.EDGES[e].growth is Growth.FULL for e in fully_grown)
    assert window._nodes == {decoder.NODES[v] for e in fully_grown for v in e}


@pytest.mark.parametrize(
    ('method', 'merger', 'eager_unroot'),
    [
        ('full', 'fast', False),
        ('full', 'slow', False),
        ('full', 'fast', True),
        ('sheets', 'fast', False),
        ('sparse', 'fast', False),
    ],
)
def test_idle_half_preserves_fault_replay(lightstim, monkeypatch, method, merger, eager_unroot):
    decoders = [
        Snowflake(
            Surface(5, 'circuit-level', scheme='frugal', rotated=True),
            method=method, merger=merger, eager_unroot=eager_unroot, **options,
        )
        for options in ({'skip_idle_half': False}, {})
    ]
    reference, candidate = decoders
    with monkeypatch.context() as sampling:
        sampling.setattr(random, 'random', random.Random(924).random)
        faults = [reference.CODE.make_error(p) for p in (0.001, 0.015) for _ in range(120)]
    final_noisy_round = len(faults) - 1
    faults.extend(set() for _ in range(2 * reference.CODE.SCHEME.WINDOW_HEIGHT))

    stages = set()
    for i, fault in enumerate(faults):
        outcomes = []
        for decoder in decoders:
            code = decoder.CODE
            floor = tuple(edge.correction for edge in decoder._LOWEST_EDGES)
            with monkeypatch.context() as injected:
                injected.setattr(code.NOISE, 'make_error', lambda _: fault.copy())
                steps = code.SCHEME.advance(0, decoder, exclude_future_boundary=i == final_noisy_round)
            logical_errors = code.SCHEME.get_logical_error()
            next_unrooted = {v for v, node in decoder.NODES.items() if node.next_unrooted}
            outcomes.append((floor, steps, logical_errors, _state(decoder), next_unrooted))
        assert outcomes[0] == outcomes[1]
        stages.add(candidate._stage)

    assert stages == {Stage.MERGING_WHOLE, Stage.MERGING_HALF}


def test_sheet_sweep_extends_past_a_downward_defect_push(lightstim):
    code_options = dict(noise='circuit-level', scheme='frugal', rotated=True)
    reference = Snowflake(Surface(3, **code_options), method='full')
    candidate = Snowflake(Surface(3, **code_options), method='sheets')
    for decoder in (reference, candidate):
        sender = decoder.NODES[1, 0, 1]
        edge, recipient_index = sender.NEIGHBORS['D']
        recipient = decoder.NODES[edge[recipient_index]]
        decoder.EDGES[edge].growth = Growth.FULL
        sender.pointer = 'D'
        sender.cid = sender.next_cid = recipient.cid
        sender.defect = sender.next_defect = True
    for node in reference.NODES.values():
        node.update_access()

    # With no active nodes, the initial sweep covers the top two sheets.
    expected = reference.merge(whole=True, log_history=False)
    steps, active, unrooted = candidate._fast_window._merge(whole=True, active=0, unrooted=0)
    assert steps == expected
    assert active == 0b110
    assert unrooted == 0
    assert _state(candidate) == _state(reference)


@pytest.mark.parametrize('rotated', [False, True])
@pytest.mark.parametrize('method', ['sheets', 'sparse'])
def test_optimised_method_unroots_broken_floor_pointers(lightstim, monkeypatch, rotated, method):
    code_options = dict(noise='circuit-level', scheme='frugal', rotated=rotated)
    reference = Snowflake(Surface(5, **code_options), method='full')
    candidate = Snowflake(Surface(5, **code_options), method=method)
    original = _FullUnrooter.start_in_merging
    broken_pointers = []

    def record_unroot(unrooter):
        node = unrooter._NODE
        if node.INDEX[-1] == 0 and 'D' in node.pointer:
            broken_pointers.append((node.INDEX, node.pointer))
        original(unrooter)

    monkeypatch.setattr(_FullUnrooter, 'start_in_merging', record_unroot)
    h = reference.CODE.SCHEME.WINDOW_HEIGHT
    top = sorted(v for v in reference.CODE.DETECTORS if v[-1] == h-1)
    rng = random.Random(372)
    saw_diagonal = False
    for _ in range(180):
        syndrome = {v for v in top if rng.random() < 0.22}
        reference_steps = reference.decode(syndrome)
        reference_unroots = sorted(broken_pointers)
        broken_pointers.clear()
        assert candidate.decode(syndrome) == reference_steps
        assert sorted(broken_pointers) == reference_unroots
        assert _state(candidate) == _state(reference)
        saw_diagonal |= any(pointer != 'D' for _, pointer in broken_pointers)
        broken_pointers.clear()
    assert saw_diagonal


@pytest.mark.parametrize('method', ['sheets', 'sparse'])
def test_optimised_diagnostics_use_full_window(lightstim, method):
    code_options = dict(d=5, noise='circuit-level', scheme='frugal', rotated=True)
    reference = Snowflake(Surface(**code_options), method='full')
    candidate = Snowflake(Surface(**code_options), method=method)
    h = reference.CODE.SCHEME.WINDOW_HEIGHT
    syndrome = {(1, 0, h-1)}
    for decoder in (reference, candidate):
        decoder.decode(syndrome)
        decoder.decode(set())
        decoder.decode(set())
        assert decoder.correction
        decoder.init_history()
        decoder.log_active_depth = True
    options = dict(log_history='fine', log_floor_history=True, time_only='all')
    assert candidate.decode(set(), **options) == reference.decode(set(), **options)
    assert len(candidate.history) == len(reference.history)
    assert candidate.floor_history == reference.floor_history
    assert candidate.active_depths == reference.active_depths
    assert _state(candidate) == _state(reference)

    for decoder in (reference, candidate):
        decoder.log_active_depth = False
    assert candidate.decode(syndrome) == reference.decode(syndrome)
    assert _state(candidate) == _state(reference)
    assert _state(candidate.history[0]) == _state(reference.history[0])
    assert not candidate._use_fast_window

    for decoder in (reference, candidate):
        decoder.CODE.SCHEME.reset()
        decoder.reset()
        decoder.decode(syndrome)
    assert _state(candidate) == _state(reference)
    assert candidate._use_fast_window


@pytest.mark.parametrize('method', ['sheets', 'sparse'])
def test_optimised_method_requires_lazy_unrooting(method):
    code = Repetition(3, 'phenomenological', scheme='frugal')
    with pytest.raises(ValueError, match='requires lazy unrooting'):
        Snowflake(code, method=method, eager_unroot=True)
    assert Snowflake(code, eager_unroot=True).method == 'full'


def test_sparse_requires_at_least_two_sheets():
    code = Repetition(3, 'phenomenological', scheme='frugal', buffer_height=0)
    with pytest.raises(ValueError, match='window height of at least 2'):
        Snowflake(code, method='sparse', _include_timelike_lowest_edges=False)
    assert Snowflake(code, _include_timelike_lowest_edges=False).method == 'full'
    assert Snowflake(code, method='sheets', _include_timelike_lowest_edges=False).method == 'sheets'


@pytest.mark.parametrize('method', ['sheets', 'sparse'])
def test_optimised_method_rejects_nodes_below_floor(method):
    code = Surface(3, 'circuit-level', scheme='frugal', _merge_redundant_edges=False)
    with pytest.raises(ValueError, match='no nodes below the floor'):
        Snowflake(code, method=method)
    assert Snowflake(code).method == 'full'


@pytest.mark.parametrize(
    'code_class, noise, code_options, neighbor_order',
    [
        (Repetition, 'phenomenological', {}, ('U', 'D', 'E', 'W')),
        (Repetition, 'phenomenological', dict(commit_height=3, buffer_height=2), ('U', 'D', 'E', 'W')),
        (Surface, 'phenomenological', {}, ('S', 'E', 'U', 'D', 'W', 'N')),
        (
            Surface, 'circuit-level', dict(circuit_level_backend='legacy'),
            ('SEU', 'S', 'SD', 'EU', 'E', 'U', 'D', 'W', 'WD', 'NU', 'N', 'NWD'),
        ),
    ],
)
@pytest.mark.parametrize('schedule', ['1:1', '2:1'])
def test_methods_match_with_other_graphs_and_decoder_rules(
        monkeypatch, code_class, noise, code_options, neighbor_order, schedule,
):
    decoders = [
        Snowflake(
            code_class(5, noise, scheme='frugal', **code_options),
            schedule=schedule, merger='slow', _neighbor_order=neighbor_order, method=method,
        )
        for method in ('full', 'sheets', None)
    ]
    assert decoders[2].method == 'sparse'
    code = decoders[0].CODE
    with monkeypatch.context() as sampling:
        sampling.setattr(random, 'random', random.Random(372).random)
        faults = [code.make_error(0.025) for _ in range(50)]
    for fault in faults + [set()] * (2 * code.SCHEME.WINDOW_HEIGHT):
        results = []
        for decoder in decoders:
            with monkeypatch.context() as injected:
                injected.setattr(decoder.CODE.NOISE, 'make_error', lambda _: fault.copy())
                scheme = decoder.CODE.SCHEME
                steps = scheme.advance(0, decoder)
            results.append((steps, scheme.get_logical_error(), _state(decoder), decoder._stage))
        assert results[0] == results[1] == results[2]
    assert all(decoder._use_fast_window for decoder in decoders[1:])


@pytest.mark.parametrize('rotated', [False, True])
@pytest.mark.parametrize('schedule', ['1:1', '2:1'])
def test_sparse_is_default_for_stim_surface_code(lightstim, rotated, schedule):
    code = Surface(3, 'circuit-level', scheme='frugal', rotated=rotated)
    decoder = Snowflake(code, schedule=schedule)
    assert decoder.method == 'sparse'
    assert decoder._use_fast_window
