"""CPU replay of the 432-weight ReLU task, float32 with AVX-512 and libmvec."""

import numpy as np

from az.native import F32, INT, kernel


def initial(seed):
    """Rows are weights, first moments and uncorrected second moments."""
    from az import zoo

    state = np.zeros((3, 432), np.float32)
    state[0] = zoo.flat(zoo.initialize(seed))
    return state


def advance(state, step, batches):
    """Apply contiguous float32 batches (updates, 10, rows) in place. ARC uses 1,024 rows.

    step counts previous updates. Equal batches repeat exactly on the same build.
    The reduction order differs from PyTorch, so long trajectories can diverge.
    """
    if state.shape != (3, 432) or not state.flags.writeable:
        raise ValueError("expected writable weights and both Adam moments")
    if batches.ndim != 3 or batches.shape[1] != 10:
        raise ValueError("supply (updates, 10, batch) inputs")
    count, _, n = batches.shape
    if n <= 0 or n % 128 or 10 * n >= 2**31 or step < 0 or step + count >= 2**31:
        raise ValueError("expected batches in blocks of 128 and a nonnegative step")
    fn = kernel(
        __file__,
        "rnn432_advance",
        (F32, INT, INT, INT, F32),
        "-march=native",
        "-mprefer-vector-width=512",
        "-fno-math-errno",
        "-fno-strict-aliasing",
    )
    fn(state, step, count, n, batches)
