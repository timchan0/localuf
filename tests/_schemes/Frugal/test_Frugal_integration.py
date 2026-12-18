import itertools

import pytest

from localuf import Surface
from localuf.decoders import Snowflake
from localuf._schemes import Frugal


@pytest.fixture
def sf_frugal3():
    sf3 = Surface(
        3,
        noise='phenomenological',
        scheme='frugal',
    )
    return sf3.SCHEME


def test_get_logical_error(sf_frugal3: Frugal):
    
    decoder = Snowflake(sf_frugal3._CODE)
    h = sf_frugal3.WINDOW_HEIGHT
    m = 0
    for error in itertools.chain(
        [
            {
                ((1, 1, h-1), (1, 1, h)),
                ((0, 1, h-1), (0, 1, h)),
            },
            {
                ((1, 1, h-1), (1, 2, h-1)),
            },
        ],
        itertools.repeat(set(), 2*h),
    ):
        sf_frugal3._raise_window()
        syndrome = sf_frugal3._load(error)
        decoder.decode(syndrome)
        m += sf_frugal3.get_logical_error()
    assert m == 0
    # below failed if pairs w/ zero pair separation (in j) are not added to `new_pairs`
    assert sf_frugal3.pairs._dc == {}


@pytest.mark.parametrize(
    ('options', 'fixed_steps'),
    [({'schedule': '1:1'}, 2), ({}, 2), ({'skip_idle_half': False}, 3)],
)
def test_run_positional_metrics_and_time_only(sf_frugal3: Frugal, options, fixed_steps):
    decoder = Snowflake(sf_frugal3._CODE, **options)

    sf_frugal3.run(decoder, 0, 1, False, False, ('min_defect_height',), 'all')

    assert decoder.confidence_score_history['min_defect_height'] == (
        [sf_frugal3.WINDOW_HEIGHT] * sf_frugal3._CODE.D
    )
    assert sf_frugal3.step_counts == [sf_frugal3._CODE.D * fixed_steps]


@pytest.mark.parametrize(
    ('options', 'passes_per_cycle'),
    [({'schedule': '1:1'}, 1), ({}, 1), ({'skip_idle_half': False}, 2)],
)
def test_run_active_depths(sf_frugal3: Frugal, options, passes_per_cycle):
    decoder = Snowflake(sf_frugal3._CODE, **options)

    sf_frugal3.run(decoder, 0, 1, log_active_depth=True)

    # The d=3 run has 3 warm-up, 3 steady-state, 3 closing and 6 cleanup cycles.
    # With no errors, each merge loop runs only the pass that finds no busy nodes.
    assert decoder.active_depths == {0: 15 * passes_per_cycle}
    assert sf_frugal3.step_counts == [0]

    sf_frugal3.run(decoder, 0, 1)

    assert decoder.active_depths == {}


def test_active_depth_sampled_before_merging(sf_frugal3: Frugal):
    decoder = Snowflake(sf_frugal3._CODE, schedule='1:1')
    decoder.log_active_depth = True
    top = sf_frugal3.WINDOW_HEIGHT - 1

    decoder.decode({(0, 0, top)})

    # The fresh defect becomes active during the first merging pass.
    assert decoder.active_depths == {0: 1, 1: 1}
