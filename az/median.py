"""Integrate decisions and the N−Z score gradient over the full Gaussian in three dimensions."""
from typing import NamedTuple

import numpy as np

from az.native import F64, INT, kernel


class Integral(NamedTuple):
    cells: np.ndarray
    preference: np.ndarray
    accuracy: np.ndarray
    score: np.ndarray
    gradient: np.ndarray
    absolute: np.ndarray


def integrate(weights):
    """Flat weights (...,32). Ties have zero sign and go to the first class on argmax."""
    x = np.ascontiguousarray(weights, dtype=np.float64)
    if x.shape[-1] != 32 or not np.isfinite(x).all():
        raise ValueError("expected finite flat weights for width four, length three")
    result = np.zeros((*x.shape[:-1], 40))
    kernel(__file__, "median", (INT, F64, F64))(x.size//32, x, result)
    acc = result[..., 3:6]
    np.testing.assert_allclose(result[..., 0], 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(acc.sum(-1), 1, atol=1e-12, rtol=0)
    assert np.all(result[..., 39]+1e-12 >= abs(result[..., 6]))
    return Integral(result[..., 1].astype(int), result[..., 2], acc, result[..., 6],
                    result[..., 7:39], result[..., 39])
