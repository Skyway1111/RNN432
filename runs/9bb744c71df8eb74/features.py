"""Rescaling-invariant summaries of one state. h_i -> c h_i leaves every one unchanged."""
import numpy as np

NAMES = ("radius", "radius_pos", "gain_pos", "gain_neg", "gain_top", "gain_top_signed", "loops", "loops_top", "units_pos", "record", "inhibit_top", "readout_even")


def features(w):
    a, R, O = w[:16].astype(float), w[16:272].reshape(16, 16).astype(float), w[272:].reshape(10, 16).astype(float)
    O = O - O.mean(0)
    g = abs(a) * np.linalg.norm(O, axis=0)
    pos = a > 0
    k = g.argmax()
    # Canonical units have unit input gain, so entry ij is the threshold shift of i per unit of input into j.
    C = R * abs(a)[None] / abs(a)[:, None]
    block = C[np.ix_(pos, pos)] if pos.any() else np.zeros((1, 1))
    top = np.sort(g)[::-1]
    return [
        abs(np.linalg.eigvals(R)).max(),
        abs(np.linalg.eigvals(block)).max(),
        g[pos].sum(), g[~pos].sum(), top[0], a[k] / abs(a[k]) * g[k],
        np.trace(R), R[k, k], pos.sum(),
        -(g[pos][:, None] * np.minimum(block, 0)).sum() / max(g[pos].sum(), 1e-9) if pos.any() else 0.0,
        -np.minimum(C[k], 0).sum(),
        (g.sum() ** 2) / (g ** 2).sum(),
    ]
