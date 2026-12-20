"""Select one member of each pair, then replay the result as a fixed training set."""

import numpy as np

from az.learner import advance, initial
from az.native import F32, INT, kernel

RULES = ("easy", "margin", "correct", "confident", "gap", "upper")
BYTE = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")


def select(state, step, candidates, rule, pairs=1024):
    """Update in place. A minus sign reverses the rule. Exact ties take member zero."""
    if state.shape != (3, 432) or not state.flags.writeable:
        raise ValueError("expected writable weights and Adam moments")
    if candidates.shape[1:] != (2, 10, 1024) or not 0 <= pairs <= 1024:
        raise ValueError("expected up to 1024 pairs per batch")
    if step < 0 or step + len(candidates) >= 2**31:
        raise ValueError("invalid step")
    key = 1 + RULES.index(rule.removeprefix("-"))
    fn = kernel(
        __file__,
        "rnn432_lesson",
        (F32, INT, INT, INT, INT, F32, BYTE),
        "-march=native",
        "-mprefer-vector-width=512",
        "-fno-math-errno",
        "-fno-strict-aliasing",
    )
    mask = np.empty((len(candidates), 1024), np.uint8)
    fn(
        state,
        step,
        len(mask),
        -key if rule.startswith("-") else key,
        pairs,
        candidates,
        mask,
    )
    return mask


def chosen(candidates, mask):
    return np.where(mask[:, None], candidates[:, 1], candidates[:, 0])


def check():
    """Independent float64 scores and exact optimizer replay without scoring."""
    from scipy.special import log_softmax

    from az.field import states, unpack

    g = np.random.default_rng(5627011)
    start = initial(5620011)
    for t in range(0, 2048, 128):
        advance(start, t, g.standard_normal((128, 10, 1024), dtype="f"))
    x = g.standard_normal((16, 2, 10, 1024), dtype="f")
    a = x[0].transpose(0, 2, 1).reshape(-1, 10).astype(float)
    w = unpack(start[0].astype(float), 16, 10)
    h, _ = states(w, a)
    z = h[-1] @ w.Wo.T
    y = a.argsort(axis=1, kind="stable")[:, -2]
    hit = z.argmax(1) == y
    q = np.arange(len(y)), y
    lp = log_softmax(z, axis=1)
    alt = z.copy()
    alt[q] = -np.inf
    gaps = (
        np.diff(np.sort(a, axis=1)[:, -3:], axis=1) / np.linalg.norm(a, axis=1)[:, None]
    )
    scores = (
        lp[q],
        z[q] - alt.max(1),
        hit.astype(float),
        lp.max(1),
        gaps.min(1),
        gaps[:, 1],
    )
    for rule, v in zip(RULES, scores, strict=True):
        d = v[1024:] - v[:1024]
        for sign in (1, -1):
            u, r = start.copy(), start.copy()
            name = rule if sign > 0 else "-" + rule
            mask = select(u, 2048, x, name, 960)
            assert not mask[:, 960:].any()
            if rule == "correct":
                np.testing.assert_array_equal(mask[0, :960], d[:960] * sign > 0)
            else:
                assert np.min(np.where(mask[0, :960], 1, -1) * sign * d[:960]) >= -2e-5
            advance(r, 2048, chosen(x, mask))
            np.testing.assert_array_equal(u, r)
    print("All selectors, withheld pairs and 16-step fixed-set replays passed.")


if __name__ == "__main__":
    check()
