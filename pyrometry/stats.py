import typing as t

import numpy as np
import numpy.typing as npt
from scipy.stats import f


def hotelling_two_sample_test(
    X: npt.NDArray[np.float64], Y: npt.NDArray[np.float64], p_v: float = 0.01
) -> t.Tuple[npt.NDArray[np.float64], float, float, t.List[bool]]:
    """Perform a two-sample Hotelling T^2 test on the given data.

    Parameters
    ----------
    X : np.ndarray
        The first sample data.
    Y : np.ndarray
        The second sample data.
    p_v : float, optional
        The p-value threshold for the test, by default 0.01.

    Returns
    -------
    np.ndarray
        The difference between the means of the two samples.
    float
        The F-statistic from the Hotelling T^2 test.
    float
        The p-value of the test.
    list[bool]
        A list of booleans indicating which features in the difference array
        are significantly different.
    """
    nx, p = X.shape
    ny, q = Y.shape

    assert p == q, "X and Y must have the same dimensionality"

    dof = nx + ny - p - 1

    assert dof > 0, "X and Y must have at least p + 1 samples"

    g = dof / p / (nx + ny - 2) * (nx * ny) / (nx + ny)

    x_mean = np.mean(X, axis=0)
    y_mean = np.mean(Y, axis=0)
    delta = x_mean - y_mean

    # np.cov returns a scalar for a single feature, but the statistic needs a
    # p x p matrix to invert.
    x_cov = np.atleast_2d(np.cov(X, rowvar=False))
    y_cov = np.atleast_2d(np.cov(Y, rowvar=False))
    pooled_cov = ((nx - 1) * x_cov + (ny - 1) * y_cov) / (nx + ny - 2)

    # Compute the F statistic from the Hotelling T^2 statistic
    statistic = g * delta.transpose() @ np.linalg.inv(pooled_cov) @ delta
    f_pdf = f(p, dof)
    p_value = 1 - f_pdf.cdf(statistic)

    # Compute the array of the stacks that are significantly different
    fs = f_pdf.ppf(1 - p_v)
    ws = pooled_cov.diagonal() * fs / g
    m: t.List[bool] = [(d**2 >= w) for d, w in zip(delta, ws)]

    return delta, statistic, p_value, m


def hotelling_paired_test(
    X: npt.NDArray[np.float64], Y: npt.NDArray[np.float64], p_v: float = 0.01
) -> t.Tuple[npt.NDArray[np.float64], float, float, t.List[bool]]:
    """Perform a paired Hotelling T^2 test on the given data.

    The i-th rows of X and Y are a pair of measurements, e.g. taken one after
    the other, so that noise common to a pair cancels out. This is the
    one-sample test on the differences X - Y.

    Parameters
    ----------
    X : np.ndarray
        The first sample data.
    Y : np.ndarray
        The second sample data, paired row by row with X.
    p_v : float, optional
        The p-value threshold for the test, by default 0.01.

    Returns
    -------
    np.ndarray
        The mean of the differences X - Y.
    float
        The F-statistic from the Hotelling T^2 test.
    float
        The p-value of the test.
    list[bool]
        A list of booleans indicating which features in the difference array
        are significantly different.
    """
    assert X.shape == Y.shape, "X and Y must have the same shape"

    n, p = X.shape
    dof = n - p

    assert dof > 0, "X and Y must have at least p + 1 pairs"

    g = n * dof / (p * (n - 1))

    D = X - Y
    delta = np.mean(D, axis=0)
    cov = np.atleast_2d(np.cov(D, rowvar=False))

    statistic = g * delta.transpose() @ np.linalg.inv(cov) @ delta
    f_pdf = f(p, dof)
    p_value = 1 - f_pdf.cdf(statistic)

    # Simultaneous intervals, as for the two-sample test
    fs = f_pdf.ppf(1 - p_v)
    ws = cov.diagonal() * fs / g
    m: t.List[bool] = [(d**2 >= w) for d, w in zip(delta, ws)]

    return delta, statistic, p_value, m
