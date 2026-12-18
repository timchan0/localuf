from localuf import Surface
from localuf.sim.accuracy import monte_carlo_pymatching


def test_monte_carlo_pymatching():
    results = monte_carlo_pymatching(
        ds=[3],
        noise_levels=[0, 0.001],
        ns=2,
        code_class=Surface,
        noise='code capacity',
    )

    assert results.columns.names == ['d', 'p']
    assert results.loc['m', (3, 0)] == 0
    assert results.loc['n'].tolist() == [2, 2]
