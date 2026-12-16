from random import gauss

import numpy as np
from scipy.stats import ttest_ind
from scipy.stats import ttest_rel

from pyrometry.analysis import compare
from pyrometry.flamegraph import FlameGraph
from pyrometry.stats import hotelling_paired_test
from pyrometry.stats import hotelling_two_sample_test


def test_hotelling_single_feature_is_student_t() -> None:
    x = [gauss(110, 5) for _ in range(20)]
    y = [gauss(100, 5) for _ in range(15)]

    delta, _, p, m = hotelling_two_sample_test(
        np.array(x)[:, None], np.array(y)[:, None]
    )

    # With one feature, Hotelling's T^2 is the square of Student's t.
    assert np.isclose(p, ttest_ind(x, y, equal_var=True).pvalue)
    assert np.isclose(delta[0], np.mean(x) - np.mean(y))
    assert len(m) == 1


def test_compare_single_stack() -> None:
    x = [FlameGraph({"a": gauss(200, 1)}) for _ in range(10)]
    y = [FlameGraph({"a": gauss(100, 1)}) for _ in range(10)]

    delta, _, p = compare(x, y)

    assert p < 0.01
    assert set(delta) == {"a"}


def test_hotelling_paired_single_feature_is_paired_t() -> None:
    x = [gauss(110, 5) for _ in range(20)]
    y = [xi + gauss(-10, 1) for xi in x]

    delta, _, p, m = hotelling_paired_test(np.array(x)[:, None], np.array(y)[:, None])

    # With one feature, the paired T^2 is the square of the paired Student's t.
    assert np.isclose(p, ttest_rel(x, y).pvalue)
    assert np.isclose(delta[0], np.mean(np.array(x) - np.array(y)))
    assert len(m) == 1


def _pairs(shift: float, n: int = 30, seed: int = 42) -> tuple:
    # Noise shared by the two runs of a pair, e.g. a slower runner, hides a
    # small shift from a two-sample test, but cancels out in a paired one.
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 100, (n, 3))
    X = 1000 + common + rng.normal(0, 1, (n, 3))
    Y = 1000 + common + rng.normal(0, 1, (n, 3))
    Y[:, 0] += shift
    return X, Y


def test_hotelling_paired_test_detects_shift() -> None:
    X, Y = _pairs(shift=5)

    delta, _, p_value, m = hotelling_paired_test(X, Y)

    assert p_value < 0.001
    assert m == [True, False, False]
    assert np.isclose(delta[0], -5, atol=1)

    # The common noise hides the same shift from the two-sample test.
    assert hotelling_two_sample_test(X, Y)[2] > 0.01


def test_hotelling_paired_test_no_shift() -> None:
    X, Y = _pairs(shift=0)

    _, _, p_value, m = hotelling_paired_test(X, Y)

    assert p_value > 0.01
    assert not any(m)


def test_hotelling_paired_test_single_feature() -> None:
    X, Y = _pairs(shift=5)

    _, _, p_value, m = hotelling_paired_test(X[:, :1], Y[:, :1])

    assert p_value < 0.001
    assert m == [True]


def test_compare_paired_fractional() -> None:
    X, Y = _pairs(shift=5)
    # Fractions of a second rather than counts, which an integer cast would
    # truncate to 0.
    x = [FlameGraph(zip("abc", row / 1e4)) for row in X]
    y = [FlameGraph(zip("abc", row / 1e4)) for row in Y]

    delta, _, p_value = compare(x, y, paired=True)

    assert p_value < 0.001
    assert set(delta) == {"a"}
