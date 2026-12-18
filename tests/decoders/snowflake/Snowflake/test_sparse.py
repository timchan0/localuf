import random

import pytest

from localuf import Surface
from localuf.constants import Growth
from localuf.decoders import Snowflake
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
@pytest.mark.parametrize('method', ['sheets', 'sparse'])
def test_optimised_method_matches_full_window(lightstim, monkeypatch, rotated, method):
    code_options = dict(noise='circuit-level', scheme='frugal', rotated=rotated)
    reference = Snowflake(Surface(3, **code_options), method='full')
    candidate = Snowflake(Surface(3, **code_options), method=method)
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
                    results.append((steps, scheme.get_logical_error(), _state(decoder)))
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
    code_options = dict(noise='circuit-level', scheme='frugal', rotated=True)
    reference = Snowflake(Surface(3, **code_options), method='full')
    candidate = Snowflake(Surface(3, **code_options), method=method)
    h = reference.CODE.SCHEME.WINDOW_HEIGHT
    syndrome = {(1, 0, h-1)}
    for decoder in (reference, candidate):
        decoder.decode(syndrome)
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
    assert not candidate._use_fast_window

    candidate.reset()
    assert candidate._use_fast_window


@pytest.mark.parametrize('method', ['sheets', 'sparse'])
def test_optimised_method_validates_decoder_configuration(lightstim, method):
    code = Surface(3, 'circuit-level', scheme='frugal')
    assert Snowflake(code, schedule='1:1').method == 'full'
    with pytest.raises(ValueError, match='default decoder rules'):
        Snowflake(code, schedule='1:1', method=method)


@pytest.mark.parametrize('rotated', [False, True])
def test_sparse_is_default_for_stim_surface_code(lightstim, rotated):
    decoder = Snowflake(Surface(3, 'circuit-level', scheme='frugal', rotated=rotated))
    assert decoder.method == 'sparse'
    assert decoder._use_fast_window
