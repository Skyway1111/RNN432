"""Accuracy and causal checks for integrating the last-arriving leader.

Finding: research/angles/rank.md
"""
from functools import cache
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre

from az import panel
from az.estimators import lattice, race_local, rank
from az.field import pack
from az.model import NAMES, SAMPLE_OPS, W, load, noisy
from az.zoo import checkpoint

DATA = Path(__file__).resolve().parents[1]/"results/experiments/rank_elimination.npz"
LEVELS = np.array([1, 2, 4, 8])
EXTENDED = 2**np.arange(9)
AGES = (24, 25, 26, 27, 29)
PRIMARY = ((.002, 128, 2080000), (.004, 96, 2080100))


def copies(sigma, n, seed):
    return [w for j, name in enumerate(NAMES) for w in noisy(load(name), sigma, n, seed+j)]


def cases():
    clean = [load(name) for name in NAMES]
    yield "clean", clean, 24
    for sigma, size, key in PRIMARY:
        yield sigma, copies(sigma, size, key), 22
    for j, age in enumerate(AGES):
        ws = []
        for k in range(5):
            w = checkpoint(k, 2**age)
            ws.extend([w, *noisy(w, .002, 8, 2086000+5*j+k)])
        yield age, ws, 21
    for row in (9, 8):
        ws = []
        for k, base in enumerate(clean):
            for w in [base, *noisy(base, .002, 8, 2080000+k)]:
                delta = w.Wo[:-1].mean(0)-w.Wo[-1]
                unit = np.argmax(np.where(w.Wi > 0, w.Wi*delta, -np.inf))
                out = w.Wo.copy()
                out[row, unit] += delta[unit]
                ws.append(w._replace(Wo=out))
        yield f"row{row+1}", ws, 21


def measure(w, serial, power):
    rng = np.random.default_rng(2081000+serial)
    hits = np.zeros(4, np.int64)
    for _ in range(2**(power-16)):
        x = rng.standard_normal((65536, 10))
        y, q = panel.choices(pack(w), x)
        ok = y == q
        final = x.argmax(1) == 9
        hits += [len(x), ok.sum(), final.sum(), (ok & final).sum()]
    return hits


def terminal(w):
    """Model accuracy conditional on the last input being largest."""
    x, idx, _, mass, factor = rank.rule(8)
    end = idx[:, 2] == 9
    hit = rank.integrate(w, x[end], idx[end])[:, 2]
    return (factor[end, 2] @ hit)/(factor[end, 2] @ mass[end, 2])


@cache
def design(n, order):
    x, idx, _, sp, f = rank.rule(n)
    work = rank.SETUP+rank.PER_LINE*len(x)
    blocks = []
    for k in np.unique(idx[:, 2]):
        keep = idx[:, 2] == k
        z = x[keep]
        i, j, _ = idx[keep].T
        t = np.arange(len(z))
        deg = 2 if order == 4 and k < 8 else order
        b, a = roots_legendre(deg)
        top = ndtr(-np.column_stack([z[:, k], z[t, j], z[t, i]]))
        bottom = np.column_stack([top[:, 1:], np.zeros(len(t))])
        u = top[:, :, None]+(.5+.5*b)*(bottom-top)[:, :, None]
        vals = -ndtri(u)
        weights = (sp[keep]*f[keep])[:, :, None]*(a/2)
        labels = idx[keep][:, [1, 2, 0], None]
        blocks.append((k, z, vals, weights, labels))
        # Three CDFs per line. Dense prefix shared up to slot k. Inverse CDF and 20 scalar ops per node.
        work += len(t)*(30+272*k+3*deg*(176+272*(9-k)+30))
    np.testing.assert_allclose(sum(b[3].sum() for b in blocks), 1.)
    return blocks, int(work)


def point(w, n, order, check=False):
    blocks, charge = design(n, order)
    total = 0.
    for k, z, vals, weights, labels in blocks:
        h = 0.
        for t in range(k):
            h = np.maximum(0., h + z[:, t, None]*w.Wi) @ w.Wh.T
        state = np.maximum(0., h[:, None, None, :]+vals[..., None]*w.Wi)
        for t in range(k+1, 10):
            state = np.maximum(0., state @ w.Wh.T + z[:, None, None, t, None]*w.Wi)
        guesses = (state @ w.Wo.T).argmax(-1)
        if check:
            from az.model import logits
            import torch
            x = np.broadcast_to(z[:, None, None, :], vals.shape+(10,)).copy()
            x[..., k] = vals
            np.testing.assert_equal(x.argsort(-1)[..., -2], np.broadcast_to(labels, vals.shape))
            pred = logits([w], torch.tensor(x).reshape(1, -1, 10))[0].argmax(-1)
            np.testing.assert_equal(guesses, pred.numpy().reshape(vals.shape))
        total += np.sum((guesses == labels)*weights)
    return total, charge


def check(counts):
    # The last unit sees relu(relu(x) - 2 relu(x)) = 0. Both kinks are at zero.
    a, r, o = (np.zeros_like(v) for v in load("example"))
    a[:2] = 1
    r[2, :2] = [1, -2]
    o[1, 2] = 1
    line = np.array([[1.5, .8, -1, -1, -1, -1, -1, -1, -1, 0.]])
    hits = rank.integrate(W(a, r, o), line, np.array([[0, 1, 8]]))
    np.testing.assert_allclose(hits[0, :3], [0, 0, ndtr(-1.5)/ndtr(1.)])
    for i, name in enumerate(NAMES):
        w = load(name)
        p, c = rank.estimate(w, rank.LEVEL)
        scale = np.geomspace(.05, 20, 16)
        alt = W(scale*w.Wi, scale[:, None]*w.Wh/scale, w.Wo/scale+2)
        np.testing.assert_allclose(rank.estimate(alt, rank.LEVEL)[0], p, atol=1e-10)
        np.testing.assert_allclose(rank.estimate(W(*(a*0 for a in w)), rank.LEVEL)[0], .1)
        assert c <= rank.LEVEL and 0 <= p <= 1
        if not i:
            point(w, 1, 4, check=True)
    w = noisy(load("example"), .002, 1, 2080000)[0]
    np.testing.assert_array_equal(measure(w, 6, 22), counts[6])
    print("Passed coincident roots, unit rescaling, ties, pointwise Torch logits and a 2^22-input recount.")


def predict(ws, levels):
    out = np.array([[rank.estimate(w, j*rank.LEVEL) for j in levels] for w in ws])
    assert np.all(out[..., 1] <= levels*rank.LEVEL)
    return out


def controls(ws, p, n, main):
    budgets = LEVELS*rank.LEVEL
    v = p[:, None]*(1.-p[:, None])*n/(n-1)
    full = v/(budgets//SAMPLE_OPS)
    print("Rivals, full MSE/iid, spent MSE/iid, cap violations and paired gain of exact rule")
    for label in [*rank.MODES[1:], "raw", "point4", "secant", "lattice"]:
        def solve(w, j):
            if label == "point4":
                return point(w, j, 4)
            if label == "lattice":
                return lattice.estimate(w, rank.LEVEL*j)
            if label == "secant":
                return race_local.solve(w, j, label)
            if label == "raw":
                _, c, stats = rank.solve(w, rank.LEVEL*j)
                return stats[-1], c
            return rank.solve(w, rank.LEVEL*j, mode=label)[:2]

        estimate, cost = np.array([[solve(w, j) for j in LEVELS] for w in ws]).transpose(2, 0, 1)
        loss = (estimate-p[:, None])**2-v/n
        gain = (loss-main)/full
        per = gain.mean(1).reshape(6, -1, 1)
        limits = panel.interval((panel.bootstrap(per.shape[1], 2087200) @ per).mean(0)[:, 0])
        print(label, np.round(loss.mean(0)/full.mean(0), 4),
              np.round(loss.mean(0)/(v/(cost//SAMPLE_OPS)).mean(0), 4),
              (cost > budgets).sum(0), np.round(np.r_[gain.mean(), limits], 4))


def run():
    with np.load(DATA) as a:
        counts, ext = a["counts"], a["extension"]
    check(counts)
    if "--check" in sys.argv:
        return
    offset = 0
    pred, obs = {}, {}
    for tag, ws, power in cases():
        sample = counts[offset:offset+len(ws)]
        assert np.all(sample[:, 0] == 2**power)
        if "--recount" in sys.argv:
            for i, w in enumerate(ws):
                np.testing.assert_array_equal(measure(w, offset+i, power), sample[i])
        offset += len(ws)
        p = sample[:, 1]/sample[:, 0]
        h = sample[:, 3]/sample[:, 2]
        print("group", tag, "models", len(ws), "reference per model", 2**power, flush=True)
        estimates = predict(ws, LEVELS)
        if tag in (.002, .004):
            loss, _, _ = panel.score(p, 2**power, estimates, LEVELS*rank.LEVEL, 2087100)
            controls(ws, p, 2**power, loss)
        if tag in AGES:
            print("s2 last input largest, observed and predicted", h[18], terminal(ws[18]))
            continue
        if tag == .004:
            continue
        ix = np.arange(len(ws))
        if tag == .002:
            ix = ix.reshape(6, -1)[:, :8].ravel()
        pred[tag] = np.column_stack([estimates[ix, -1, 0], [terminal(ws[k]) for k in ix]])
        obs[tag] = np.column_stack([p[ix], h[ix]])
    assert offset == len(counts)
    for label, data in [("observed", obs), ("forecast", pred)]:
        print(label, "clean last-is-maximum accuracy before, after changing row 10 and row 9")
        print(np.stack([data["clean"][:, 1], data["row10"][::9, 1], data["row9"][::9, 1]], axis=1).round(5))
    for j, k in (("row10", .002), ("row9", .002), ("row10", "row9")):
        def noisy_only(v):
            return v if len(v) == 48 else v[np.arange(54) % 9 > 0]

        delta, ref = [noisy_only(z[j])-noisy_only(z[k]) for z in (pred, obs)]
        print(j, k, "overall and last-is-maximum signs of 48", (delta*ref > 0).sum(0),
              "observed, predicted mean", ref.mean(0).round(6), delta.mean(0).round(6))
    for g, sigma in enumerate((.002, .004)):
        ws = copies(sigma, 24, 2087400+10*g)
        if "--recount" in sys.argv:
            for i, w in enumerate(ws):
                count = panel.reference(w, 2**22, 2087500+g*len(ws)+i).sum()
                assert count == ext[g, i]
        print("Separate exploratory high-budget test", sigma, "24 copies/base")
        panel.score(ext[g]/2**22, 2**22, predict(ws, EXTENDED), rank.LEVEL*EXTENDED, 2087900)
    panel.timing(copies(.002, 8, 2080000), LEVELS*rank.LEVEL, {"rank": rank.estimate}, 2087100)


if __name__ == "__main__":
    run()
