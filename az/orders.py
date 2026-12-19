"""Orthogonal decomposition of disjoint teaching signals by input subset size."""
from operator import index

import numpy as np
from scipy.special import ndtr

from az.native import F64, INT, kernel


def project(x, degree=None):
    """Return centered N and N−Z components, indexed by example, order minus one and class."""
    x = np.asarray(x, dtype=np.float64)
    m, n = x.shape
    degree = n if degree is None else index(degree)
    if not 3 <= n <= 16 or not 1 <= degree <= n:
        raise ValueError("require 3 to 16 inputs and an order between 1 and the input count")
    if not np.isfinite(x).all():
        raise ValueError("expected finite Gaussian inputs")
    u = np.ascontiguousarray(ndtr(x))
    out = np.empty((m, 2, degree, n))
    kernel(__file__, "project", (INT, INT, INT, F64, F64))(m, n, degree, u, out)
    return out[:, 0], out[:, 1]
