"""usage: filmscore.py DIR   What happens in the first 4,096 updates, and when tiny differences grow."""
import sys
from pathlib import Path

import numpy as np

np.set_printoptions(precision=2, suppress=True, linewidth=200)
X = np.random.default_rng(5823000).standard_normal((2048, 10)).astype("f")
Y = np.argsort(X, 1)[:, -2]


def look(W):
    """Per network: loss, accuracy, and per unit the share of (input, step) and of last steps where it is on."""
    W = np.asarray(W, "f")
    a, R, O = W[:, :16], W[:, 16:272].reshape(-1, 16, 16), W[:, 272:].reshape(-1, 10, 16)
    h, on = np.zeros((len(W), len(X), 16), "f"), []
    for t in range(10):
        z = h @ R.swapaxes(1, 2) + X[None, :, t, None] * a[:, None]
        h = np.maximum(z, 0)
        on.append((z > 0).mean(1))
    s = h @ O.swapaxes(1, 2)
    s = s - s.max(2, keepdims=True)
    p = np.exp(s)
    q = p[:, np.arange(len(X)), Y] / p.sum(2)
    return -np.log(q + 1e-30).mean(1), (s.argmax(2) == Y).mean(1), np.array(on).transpose(1, 0, 2), h.mean(1), O


if __name__ == "__main__":
    F = sorted(Path(sys.argv[1]).glob("film-*.npz"))
    rows, D, C = [], [], []
    for f in F:
        W = np.load(f)["W"][:, :, 0].astype(float)
        L, A, on, m, O = look(W[0])
        last = on[:, -1]
        sw = ((last > 0.05) & (last < 0.95)).sum(1)
        rows.append(np.stack([L, A, sw, (last >= .95).sum(1), (last <= .05).sum(1), np.linalg.norm(W[0], axis=1), np.abs(W[0, :, :16]).mean(1)], 1))
        d = W[1:] - W[:1]
        n = np.linalg.norm(d, axis=2)
        D.append(n.T)
        C.append((d[0] * d[1]).sum(1) / n[0] / n[1])
    rows, D, C = np.array(rows), np.array(D), np.array(C)
    np.savez(f"{sys.argv[1]}/look.npz", rows=rows, D=D, C=C)
    lg = np.log2(D / D[:, :1]).mean(2)
    print(len(F), "starts, medians (growth: doublings of a tiny difference since birth, quartiles over starts)")
    print("update  loss  acc  switching  always-on  silent  |w|   |input|   growth 25% 50% 75%    the two copies' differences align |cos|")
    for i in list(range(0, 17)) + list(range(18, 65, 4)):
        r = np.median(rows[:, i], 0)
        print(f"{64 * i:5d}  {r[0]:.3f} {r[1]:.3f}   {rows[:, i, 2].mean():5.2f}     {rows[:, i, 3].mean():5.2f}    {rows[:, i, 4].mean():5.2f}   {r[5]:.2f}  {r[6]:.3f}    {np.quantile(lg[:, i], [.25, .5, .75])}    {np.median(np.abs(C[:, i])):.2f}")
