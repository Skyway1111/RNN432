"""Train a learner in which chosen units skip their ReLU at chosen steps. With no such unit it equals az.learner."""
import numpy as np

from az.native import F32, INT, kernel


def advance(state, step, batches, passing):
    """passing is 16 units by 10 steps. A nonzero entry hands the drive on unrectified, forward and backward."""
    count, _, n = batches.shape
    f = kernel(__file__, "passing_advance", (F32, INT, INT, INT, F32, F32), "-march=native", "-mprefer-vector-width=512", "-fno-math-errno", "-fno-strict-aliasing")
    f(state, step, count, n, batches, np.ascontiguousarray(passing, "f"))


def respond(w, x, passing=None):
    """Drives of every unit at every step (step, row, unit), and the scores."""
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
    h, Z = np.zeros((len(x), 16), "f"), []
    for t in range(10):
        z = h @ R.T + x[:, t, None] * a
        h = np.maximum(z, 0) if passing is None else np.where(passing[:, t] > 0, z, np.maximum(z, 0))
        Z.append(z)
    return np.array(Z), h @ O.T
