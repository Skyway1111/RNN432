"""Gaussian matched states, order-preserving controls, and paired choices."""

from functools import lru_cache

import numpy as np
from learn import TIMES
from scipy.special import ndtr, ndtri

from az.field import unpack
from experiments.reversal import advance

ROWS = 8192
MAIN = 952100
COLS = (
    "acc",
    "tie",
    "max",
    "min",
    "third",
    "chosen",
    "own",
    "div",
    "wrong",
    "ww",
    "right",
    "strict",
    "D",
    "rankD",
    "uniformD",
    "ratio",
    "lo",
    "hi",
    "J",
    "lo3",
    "hi3",
    "J3",
    "select",
    "same",
    "errsame",
    "rankerr",
    "condrank",
    "D3",
    "D4",
    "D5",
    "D6",
    "D7",
    "D8",
    "D9",
    "D10",
)


def replace_lower(x, k, u, ordered=False):
    """Keep the two leaders of the prefix, including positions, and the suffix."""
    rows = np.arange(len(x))[:, None]
    order = x[:, :k].argsort(1)
    s = x[rows, order[:, -2:-1]]
    y = x.copy()
    if ordered:
        u = np.sort(u, axis=1)
    y[rows, order[:, :-2]] = ndtri(ndtr(s) * u)
    assert np.array_equal(y.argsort(1)[:, -2:], x.argsort(1)[:, -2:])
    return y


def replace_one(x, k, u):
    """Redraw prefix minimum between its global-order neighbors."""
    rows = np.arange(len(x))
    j = x[:, :k].argmin(1)
    a = x[rows, j, None]
    low = np.max(np.where(x < a, x, -np.inf), axis=1)
    high = np.min(np.where(x > a, x, np.inf), axis=1)
    y = x.copy()
    y[rows, j] = ndtri(ndtr(low) + u * (ndtr(high) - ndtr(low)))
    return y


@lru_cache(maxsize=8)
def panel(n, seed=MAIN, count=ROWS):
    rng = np.random.default_rng(seed + n)
    x = rng.normal(size=(count, n))
    u = {k: rng.random((count, k - 2)) for k in range(3, n + 1)}
    edits = {f"D{k}": (k, replace_lower(x, k, u[k])) for k in u}
    edits["lo"] = (n, replace_lower(x, n, u[n], True))
    edits["hi"] = (n, -replace_lower(-x, n, u[n], True))
    if n == 4:
        edits["lo3"] = (3, replace_one(x, 3, u[3][:, 0]))
        edits["hi3"] = (3, -replace_one(-x, 3, u[3][:, 0]))
    rank = x.argsort(1).argsort(1)
    for name, (k, y) in edits.items():
        assert np.array_equal(y[:, k:], x[:, k:])
        if name[0] != "D":
            assert np.array_equal(y.argsort(1), x.argsort(1))
        if name[0] != "h":
            i = x[:, :k].argsort(1)[:, -2:]
            np.testing.assert_array_equal(i, y[:, :k].argsort(1)[:, -2:])
            np.testing.assert_array_equal(np.take_along_axis(x, i, 1), np.take_along_axis(y, i, 1))
    return x, rank, edits


def logits(w, x, k=None, base=None):
    h = advance(w, np.zeros((len(x), len(w.Wi))), x[:, :k])
    if k is not None and k < x.shape[1]:
        h = advance(w, h, base[:, k:])
    return h @ w.Wo.T


def rank_law(ranks, n):
    return np.bincount(ranks, minlength=n) / len(ranks)


def primary(w, arm, design, all_cuts=False, reference=None, selector=None):
    x, rank, edits = design
    b, n = x.shape
    ix = np.arange(b)
    p = max(n - 1, 3)
    z = logits(w, x)
    c = z.argmax(1)
    pos = rank[ix, c]
    r = rank_law(pos, n)
    acc = r[-2]
    tied = (z == z[ix, c, None]).sum(1) > 1
    wrong = pos != n - 2
    scores = {
        "acc": acc,
        "tie": tied.mean(),
        "max": r[-1],
        "min": r[0],
        "third": r[-3],
        "chosen": x[ix, c].mean(),
        "own": {"R": r[-3], "E": (r[-3] + acc) / 2, "S": (r[-1] + acc) / 2}.get(arm, acc),
        "div": 1 - (rank_law(c, n) ** 2).sum(),
        "uniformD": 1 - acc**2 - (1 - acc) ** 2 / (n - 1),
    }
    if selector is not None:
        x0, rank0, _ = selector
        chosen0 = logits(w, x0).argmax(1)
        r0 = rank_law(rank0[np.arange(len(x0)), chosen0], n)
        scores["select"] = r0[-2]
    else:
        r0 = r
    for name, (k, y) in edits.items():
        if not all_cuts and name.startswith("D") and k not in (n, p):
            continue
        edited = logits(w, y, k, x)
        c1 = edited.argmax(1)
        change = c1 != c
        scores[name] = change.mean()
        if name == f"D{p}":
            tied1 = (edited == edited[ix, c1, None]).sum(1) > 1
            scores["D"] = change.mean()
            scores["strict"] = (change & ~tied & ~tied1).mean()
            scores["wrong"] = (change & wrong).mean()
            scores["right"] = (change & ~wrong).mean()
            scores["ww"] = (change & wrong & (rank[ix, c1] != n - 2)).mean()
            ranks1 = y.argsort(1).argsort(1)
            scores["rankD"] = 1 - (r0[rank] * r0[ranks1]).sum(1).mean()
            scores["ratio"] = change.mean() / (2 * (1 - acc)) if acc < 1 else np.nan
    scores["J"] = scores["hi"] - scores["lo"]
    if n == 4:
        scores["J3"] = scores["hi3"] - scores["lo3"]
    if reference is not None:
        eq = c == reference
        scores["same"] = eq.mean()
        scores["errsame"] = (eq & wrong).mean()
        scores["rankerr"] = r0[pos[wrong]].sum() / b
        scores["condrank"] = scores["rankerr"] / (1 - r0[-2]) if r0[-2] < 1 else np.nan
    return np.array([scores.get(s, np.nan) for s in COLS]), c


def labels(name, repeat=False):
    d, n, a = name.split("_")
    if repeat:
        times = (2048, 4096)
        if n == "10" and a == "N":
            times = (1024, 2048, 4096, 8192)
    else:
        times = TIMES if a == "N" else TIMES[1:-1]
    return int(d), int(n), a, times


def score_seed(args):
    paths, pred, base, count = args
    out = {}
    for name, states in paths.items():
        d, n, a, times = labels(name, base == MAIN + 10)
        design = panel(n, base, count)
        selector = panel(n, MAIN + 20, count)
        ref = None
        if name in pred:
            w = unpack(pred[name], d, n)
            out[f"{name}_F"], ref = primary(w, a, design)
        for t in times:
            w = unpack(states[TIMES.index(t)].astype(float), d, n)
            scores, _ = primary(
                w,
                a,
                design,
                a == "N" or t == 4096,
                ref if t == 2048 else None,
                selector if t in (2048, 4096) else None,
            )
            out[f"{name}_{t}"] = scores
    return out
