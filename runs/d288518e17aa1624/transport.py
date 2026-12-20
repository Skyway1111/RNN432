"""Can a fixed gate dictionary read a sequence and forecast a prescribed change?"""

import numpy as np
from scipy.special import ndtr, ndtri

from decoder import GROUPS, Batch, counts, pulse, regression, rng, state
from report import metrics, simultaneous, table

SEEDS = (5518000, 5519000)
FULL = ("fixed", "nearest_q", "ols_q", "true_q", "ols_affine", "true_affine", "nearest_mask",
        "ols_mask", "true_mask", "low_high", "median", "true_rankLH", "actual_q", "native")
SWAP = ("full", "half", "matched_top", "matched_lower")
RULES = ("mean", "true_pair", "target_pair", "other_pair", "nearest", "ols", "actual_rank", "typical",
         "local", "mid", "swap_class", "no_base")
OSTAT = ("N", "changed", "predChanged", "exactChanged", "allSame", "wrong", "keptWrong")


def secant(d, e):
    return np.divide(d.clip(min=0) - e.clip(min=0), d - e, out=(d > 0).astype(float), where=d != e)


def dictionary(w):
    """Each ordered pair is a two-leader prefix. Read out the hinge slope and offset."""
    a, r, _ = w
    j, k = np.nonzero(~np.eye(9, dtype=bool))
    h = state(w, np.eye(9)[j] + np.eye(9)[k] * .5)
    out = np.zeros((9, 9, 2, 16))
    out[j, k] = (h @ r.T)[:, None] + np.array([1.5, 0.])[None, :, None] * a
    q = secant(out, out.swapaxes(0, 1))
    offset = out.clip(min=0) - q * out
    np.testing.assert_allclose(offset, offset.swapaxes(0, 1), atol=1.e-10)
    return j, k, h, q, offset, out > 0


def infer(h, cal, train, j, k, templates):
    # Cosine nearest pulse after per-unit normalization. Least squares uses only calibration ranks.
    scale = np.mean(templates ** 2, 0) ** .5
    scale[scale == 0] = 1
    z = templates / scale
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(min=1.e-12)
    m = ((h / scale) @ z.T).argmax(1)
    a, b = train[:, :-1].argsort(1)[:, -1:-3:-1].T
    target = np.hstack([np.eye(9)[a], np.eye(9)[b]])
    scores = h @ regression(cal.h, target)
    l = (scores[:, j] + scores[:, 9 + k]).argmax(1)
    return (j[m], k[m]), (j[l], k[l])


def measure(data, native, pred, label):
    changed = data.win != native
    same = native == pred
    wrong = native != label
    y = np.array((np.ones(len(pred), bool), changed, pred != data.win, changed & same, same, wrong, wrong & same))
    rows = np.array([np.bincount(data.rank, v, minlength=3) for v in y]).T
    return np.vstack([rows.sum(0), rows])


def choices(w, seed, n):
    a, r, o = w
    detector = pulse(w)
    x, train = [rng(seed, k).normal(size=(n, 10)) for k in (0, 1)]
    data, cal = Batch(w, x, detector), Batch(w, train, detector)
    j, k, h, q, offset, masks = dictionary(w)
    # The names "nearest" and "ols" denote weight-only and rank-calibrated selectors.
    near, ols = infer(data.h, cal, train, j, k, h)
    x1, x2, x3, x4 = x[:, :-1].argsort(1)[:, -1:-5:-1].T
    pairs = []
    for u, v in (near, ols):
        pairs.extend([np.sum(u == x1), np.sum(v == x2),
                      np.sum(((u == x1) & (v == x2)) | ((u == x2) & (v == x1)))])
    rows = np.arange(n)
    def change(u, v):
        z = x[:, :-1].copy()
        z[rows, u], z[rows, v] = z[rows, v], z[rows, u]
        return state(w, z) @ r.T - data.r

    delta = change(x1, x2)
    lower = change(x3, x4)
    col = np.sum((o - o.mean(0)) ** 2, axis=0)
    norm = [np.sqrt((v ** 2) @ col)[:, None] for v in (delta, lower)]
    matched = [v * np.minimum(*norm) / t.clip(min=1.e-20) for v, t in zip((delta, lower), norm)]
    np.testing.assert_allclose((matched[0] ** 2) @ col, (matched[1] ** 2) @ col, atol=1.e-8, rtol=1.e-9)

    s, d = data.mode, data.d
    level = -data.r[:, detector:detector + 1] / a[detector]
    fixed = q[j, k].mean(0)[s]
    guessed = q[near[0], near[1], s]
    fitted = q[ols[0], ols[1], s]
    correct = q[x1, x2, s]
    at = np.where(s[:, None] == 0, 1.5 * level.clip(min=0), 0.)
    typical = data.r + at * a
    median = np.where(s[:, None] == 0, -ndtri(.5 * ndtr(-level)), ndtri(.5 * ndtr(level)))
    actual = secant(d, d + delta)
    fitted_offset = level.clip(min=0) * offset[ols[0], ols[1], s]
    true_offset = level.clip(min=0) * offset[x1, x2, s]
    full = []
    for v in (fixed * d, guessed * d, fitted * d, correct * d, fitted * d + fitted_offset, correct * d + true_offset,
              masks[near[0], near[1], s] * d, masks[ols[0], ols[1], s] * d, masks[x1, x2, s] * d,
              (typical > 0) * d, (data.r + median * a > 0) * d, masks[x1, x2, data.record] * d,
              actual * d, data.u):
        full.append(counts(data, v @ o.T))
    assert len(full) == len(FULL)
    edits = []
    for m, diff in enumerate((delta, delta / 2, *matched)):
        final = (d + diff).clip(min=0) @ o.T
        target = final.argmax(1)
        u, v = (x1, x2) if m < 3 else (x3, x4)
        label = np.where(data.label == u, v, np.where(data.label == v, u, data.label))
        # At partial or matched dose there is no unique task label. Report only behavioral agreement there.
        pred = []
        for gates in (fixed, correct, q[u, v, s], q[x3, x4, s], guessed, fitted, q[x1, x2, data.record],
                      secant(typical, typical + diff), d > 0, (d + diff / 2) > 0):
            pred.append((data.z + (diff * gates) @ o.T).argmax(1))
        pred.extend((np.where(data.win == u, v, np.where(data.win == v, u, data.win)),
                     (correct * (d + diff) @ o.T).argmax(1)))
        assert len(pred) == len(RULES)
        stats = np.stack([measure(data, target, v, label) for v in pred])
        if m:
            stats[..., -2:] = 0
        edits.append(stats)
    return np.array(full), np.array(edits), np.array(pairs)


def f1(e):
    n, actual, predicted, same, agree, error, kept = np.moveaxis(e, -1, 0)
    return 2 * same / (actual + predicted)


def report(saved, n):
    full, edits, pairs = saved
    for panel in range(2):
        for tag, group in zip("AB", GROUPS):
            d = full[panel, group].sum(0)
            e = edits[panel, group].sum(0)
            print("panel", panel, tag, "recover first, second, unordered pair: nearest / rank-calibrated",
                  (pairs[panel, group].mean(0) / n).round(6))
            print("10-way: all, H, M, L. task agreement sameWrong/errors")
            table(FULL, np.hstack([metrics(d[:, i])[:, :3] for i in range(4)]))
            print("Full swap, changed fraction all H M L", (e[0, 0, :, 1] / e[0, 0, :, 0]).round(6))
            print("Exact change F1 all H M L, all-agreement, same wrong/target errors")
            table(RULES, np.column_stack([f1(e[0]), e[0, :, 0, 4] / e[0, :, 0, 0],
                                          e[0, :, 0, 6] / e[0, :, 0, 5]]))
            print("Full / half / norm matched top / norm matched lower. Native change mass",
                  (e[:, 0, 0, 1] / e[:, 0, 0, 0]).round(6))
            table(RULES, f1(e[:, :, 0]).T)
    rows = []
    for group in GROUPS:
        e = edits[0, group, 0]
        d = full[0, group, :, 0]
        # Differences below average the per-learner F1, not the pooled ratio.
        z = f1(e[:, :, 3])
        allf = f1(e[:, :, 0])
        assert np.isfinite(z).all() and np.isfinite(allf).all()
        y = np.column_stack((z[:, 1] - z[:, 0], z[:, 1] - z[:, 3], allf[:, 1] - allf[:, 9],
                             (d[:, 3, 2] - d[:, 0, 2]) / n, (d[:, 5, 2] - d[:, 3, 2]) / n,
                             (d[:, 8, 2] - d[:, 5, 2]) / n, (d[:, 9, 2] - d[:, 0, 2]) / n))
        rows.append((y, np.ones_like(y)))
    ci, z = simultaneous(rows, 5513002)
    print("Exploratory 20k simultaneous 95%, 5513002. Per-learner F1 then agreement contrasts. z", round(z, 6))
    names = ("low pair-mean", "low pair-other", "all pair-mid", "pair-fixed", "add offset",
             "mask-affine", "typical-fixed")
    table([f"{k} {name}" for k in "AB" for name in names], ci)
