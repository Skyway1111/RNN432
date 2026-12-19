"""Post hoc controls on the very same terminal contexts as the registered scores."""
import sys

import numpy as np

from probe import BLOCK, END, HERE, PANELS, WEIGHTS, forward, sample, switches
from replay import draw
from report import BOOT, pointwise

LABELS = ["add", "gate", "opposite", "local", "donor", "mean", "calibrated"]


def calibrated(z, y, f):
    # Nearest additive logits on each 2x2. Match total errors with one shared label bias.
    a = z.mean(2, keepdims=True)+z.mean(4, keepdims=True)-z.mean((2, 4), keepdims=True)
    idx = np.broadcast_to(y[:, None, None, :, None, None], (*z.shape[:-1], 1))
    right = np.take_along_axis(a, idx, axis=-1)[..., 0]
    np.put_along_axis(a, idx, -np.inf, axis=-1)
    def pack(v):
        return v.swapaxes(2, 3).reshape(len(z), 1, 3, 4)
    m = pack(a.max(-1)-right)
    k = pack(f).sum(-1, keepdims=True)
    order = (-m).argsort(axis=-1)
    keep = order.argsort(axis=-1) < k
    gap = np.where(keep, m, np.inf).min(-1)-np.where(keep, -np.inf, m).max(-1)
    assert np.all(keep.sum(-1, keepdims=True) == k)
    return keep.reshape(len(z), 1, 3, 2, 2).swapaxes(2, 3), gap < 1e-12


def diagnostic(z, guesses, y, q):
    cls = z.argmax(-1)
    f = cls != y[:, None, None, :, None]
    g, ties = calibrated(z, y, f)
    def mass(v):
        return (v.mean(1)*q).sum(1)
    def terms(err):
        d = err[..., 1].astype(float)-err[..., 0]
        i = (d[:, :, 0]-d[:, :, 1])**2/4
        return mass((d*d).mean(2))/2, mass(i), i
    w, i, mixed = terms(f)
    wc, ic, _ = terms(g)
    rival = np.where(f, cls, -1).max(-1)
    opposite = mixed == 1
    conflict = opposite & (rival[:, :, 0] == rival[:, :, 1])
    truth, fitted = (e[..., 1] ^ e[..., 0] for e in (f, g))
    # F1 for post-hoc fit compares the two fitted corners within each row.
    extra = [mass(v.mean(2)) for v in (fitted, fitted & truth)]
    return np.column_stack((switches(z, guesses, y, q), *extra, w, i, wc, ic,
                            mass(opposite), mass(conflict), mass(ties)))


def compute(panel):
    seed, n, _ = PANELS[panel]
    rng = np.random.default_rng(seed)
    with np.load(WEIGHTS) as db:
        models = [tuple(db[f"s{s}.{END}.{key}"] for key in ("Wi", "Wh", "Wo")) for s in range(5)]
    result = np.zeros((n//BLOCK, 5, 2, 22))
    for block in range(n//BLOCK):
        h, y, x, q = (draw if panel == "replay" else sample)(rng, BLOCK)
        for k in range(4, 9):
            idx, = np.where(y[:, 1] == k)
            if not len(idx):
                continue
            # Group the independent prefix pairs, then remove duplicates only in the second row.
            same = np.all(h[idx, :, 0] == h[idx, :, 1], axis=-1).ravel()
            for w in models:
                z, pred = forward(w, h[idx], x[idx//2], k, True, stress=True)
                def split(v):
                    return v.reshape(2*len(idx), 1, *v.shape[2:])
                d = diagnostic(split(z), [split(v) for v in pred],
                               y[idx].repeat(2, 0), q[idx//2].repeat(2, 0))
                result[block, k-4, 0] += d.sum(0)
                result[block, k-4, 1] += d[~same].sum(0)
    result /= 5*BLOCK*4
    if panel != "smoke":
        with np.load(HERE/f"{panel}.npz") as db:
            primary = db["stats"][:, 1, :, -11:].mean(1)
        np.testing.assert_allclose(result[:, :, 0, :11].sum(1), primary, atol=1e-13)
        np.savez_compressed(HERE/f"stress-{panel}.npz", sums=result)
    print(f"{panel}: {len(result)} stress blocks complete")


def metrics(a):
    out = {name:2*a[..., 2+2*j]/(a[..., 0]+a[..., 1+2*j]) for j, name in enumerate(LABELS)}
    w, i, wc, ic, opposite, same, ties = np.moveaxis(a[..., -7:], -1, 0)
    out.update(gate_gain=out["gate"]-out["add"], gate_mean=out["gate"]-out["mean"],
               W=wc/w, I=ic/i, checker=opposite/i, conflict=same/i, obstruction=same/4, ties=ties)
    return out


def report(panel):
    with np.load(HERE/f"stress-{panel}.npz") as z:
        a = z["sums"]
    seed = 5148003+(panel == "replay")
    print(f"\n{panel} exploratory k=5..9 by arrival, F1 and calibrated/original ratios, q weighted")
    by_k = metrics(a[:, :, 0].mean(0))
    print("k  " + "".join(f"{k:>12}" for k in (*LABELS, "W", "I")))
    for k in range(5):
        print(k+5, " ", "".join(f"{by_k[m][k]:12.6f}" for m in (*LABELS, "W", "I")))
    rng = np.random.default_rng(seed)
    n = len(a)
    freq = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=BOOT)))/n
    for mode in (0, 1):
        b = metrics(freq @ a[:, :, mode].sum(1))
        print(f"distinct only={bool(mode)} root {seed}, pointwise 95%")
        for key in b:
            pointwise(key, b[key])


if __name__ == "__main__":
    for p in sys.argv[1:]:
        if p == "report":
            for name in ("main", "replay"):
                report(name)
        else:
            compute(p)
