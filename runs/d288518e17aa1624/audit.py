"""Independent scoring path using stock torch recurrence and a pivoted QR fit."""
import sys

import numpy as np
import torch
from scipy.linalg import lstsq

from az import field, impulse, model
from decoder import DEC, EDIT, ORDER, ROOT, SEEDS, experiment, quartets, rng
from experiments.veto import models


def stock(w, x):
    z, acts, _ = model.trace(w, torch.from_numpy(x))
    return z.numpy(), acts[:, -2].relu().numpy(), acts[:, -1].numpy()


def true_q(w, inputs):
    p, t, a, b, x, _ = inputs
    _, hp, _ = stock(w, np.c_[p, x[:, 0]])
    _, ht, _ = stock(w, np.c_[t, x[:, 0]])
    r = np.stack([hp, ht]) @ w.Wh.T
    dr = r[0] - r[1]
    # Segment length above the cut, including exact zero-length fallback.
    den = abs(dr)[:, None]
    hi = r.max(0)[:, None] + x[:, :, None] * w.Wi
    active = np.divide(np.minimum(hi.clip(min=0), den), den, out=(hi > 0).astype(float), where=den > 0)
    return dr * (w.Wo[a] - w.Wo[b]), active


def audit(w, seed, saved, j):
    n = 4096
    ds, ts = [quartets(rng(seed, k), n, 10) for k in range(2)]
    p, t, a, b, x, _ = ts
    _, donor = true_q(w, ds)
    c, q = true_q(w, ts)
    qb = donor.mean(0)
    # Direct comparison using four complete sequences per recipient.
    z = np.stack([stock(w, np.c_[hist, v])[0] for hist in (p, t) for v in x.T])
    i = np.arange(n)
    f = (z[:, i, a] - z[:, i, b]).T
    G = f[:, :2] - f[:, 2:]
    np.testing.assert_allclose(np.einsum("ij,ikj->ik", c, q), G, atol=3e-10, rtol=1e-10)
    actual = G * [1, -1] > 0
    for name, gate in (("F", q), ("donor", donor), ("mean", qb[None])):
        ok = np.einsum("ij,ikj->ik", c, gate) * [1, -1] > 0
        observed = np.stack([ok, actual & ~ok, ~actual & ok, actual != ok]).sum(1).T
        np.testing.assert_array_equal(observed, saved["order"][j, ORDER.index(name), :, :4])
    train, test = [rng(seed, k).standard_normal((2 * n, 10)) for k in (2, 3)]
    both = np.vstack([train, test])
    z, h, d = stock(w, both)
    unit = np.mean((impulse.pulse(w)[0] - 1) ** 2, 1).argmin()
    x = both[:, -1]
    r = h @ w.Wh.T
    mode = (x <= -r[:, unit] / w.Wi[unit]).astype(int)
    design = np.c_[h, x]
    active = d.clip(min=0)
    tr = np.arange(4 * n) < 2 * n
    def project(mask):
        f = design[mask]
        scale = np.sqrt(np.mean(f * f, 0))
        scale[scale == 0] = 1
        beta = lstsq(f / scale, active[mask], cond=1e-11, lapack_driver="gelsy")[0]
        return (design / scale) @ beta

    pred = np.where(mode[:, None] == 0, project(tr & (mode == 0)), project(tr & (mode == 1)))
    pooled = project(tr)
    g = d * qb[mode]
    norm2 = np.var(w.Wo, axis=0)
    resid = active - pred
    patch = np.argmax(np.mean(resid[tr] ** 2, axis=0) * norm2)
    edit = np.argmax(norm2 * (qb[0] - qb[1]) ** 2 * np.mean(r[tr] ** 2, 0))
    np.testing.assert_array_equal([unit, patch, edit], saved["ids"][j, [0, 1, 3]])
    native = z[~tr].argmax(1)
    label = np.argpartition(test, -2)[:, -2]
    miss = label != native

    def measure(u):
        win = (u @ w.Wo.T).argmax(1)
        ok, same = win == label, win == native
        return np.array([len(test), ok.sum(), same.sum(), miss.sum(), np.sum(miss & same)])

    for k, u in (("mean", g), ("pulse", pred), ("pooled", pooled)):
        np.testing.assert_array_equal(measure(u[~tr]), saved["decision"][j, DEC.index(k), 0, :5])
    trials = []
    for m in range(16):
        hybrid = pred[~tr].copy()
        hybrid[:, m] = active[~tr, m]
        trials.append(measure(hybrid))
    for k, u in (("restore", trials[patch]), ("uniform", np.mean(trials, 0))):
        np.testing.assert_array_equal(u, saved["decision"][j, DEC.index(k), 0, :5])

    # Recompute final layer with the chosen recurrent row physically zeroed.
    rec = w.Wh.copy()
    rec[edit] = 0
    edited = np.maximum(h[~tr] @ rec.T + x[~tr, None] * w.Wi, 0)
    target = (edited @ w.Wo.T).argmax(1)
    shift = edited[:, edit] - pred[~tr, edit]
    forecast = (z[~tr] + np.outer(shift, w.Wo[:, edit])).argmax(1)
    stats = np.array([np.sum(forecast != native), np.sum(target != native),
                      np.sum((forecast == target) & (native != target))])
    np.testing.assert_array_equal(stats, saved["edit"][j, EDIT.index("pulse"), :3])


def transform(w, g):
    p = g.permutation(len(w.Wi))
    s = np.exp(g.uniform(-3, 3, len(w.Wi)))
    return model.W(s * w.Wi[p], w.Wh[p][:, p] * s[:, None] / s, w.Wo[:, p] / s), p


def invariance(ws, j):
    # Same transformation at both ages for the W-F exchange.
    a, b = [field.unpack(w, 16, 10) for w in ws]
    aa, p = transform(a, rng(5513100 + j, 1))
    bb, _ = transform(b, rng(5513100 + j, 1))
    left = experiment(a, b, 5513100 + j, 512)
    right = experiment(aa, bb, 5513100 + j, 512)
    for x, y in zip(left[:3], right[:3], strict=True):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(left[-1][:4], p[right[-1][:4]])
    np.testing.assert_array_equal(left[-1][4:], right[-1][4:])


def main():
    smoke = "--smoke" in sys.argv
    selected = [0, 303] if smoke else list(range(304))
    ms = models()[:, [1, 3]]
    print("Stock archive path experiments.veto.models, PyTorch float64 trace, scipy gelsy. Audit learner count", len(selected))
    from decoder import models as alt
    np.testing.assert_array_equal(ms, alt())
    with np.load(ROOT / "counts.npz") as data:
        saved = {k: data[k][0] for k in data.files}
    for i in selected:
        w = field.unpack(ms[i, 1], 16, 10)
        audit(w, SEEDS[0] + i, saved, i)
        invariance(ms[i], i)
    print("All selected primary counts matched, including edit and every one-unit restoration mean.")
    print("Permutation and positive non-dyadic rescaling: exact counts and mapped IDs, PCG64 5513100+j, n=512.")


if __name__ == "__main__":
    main()
