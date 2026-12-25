"""usage: robust.py DIR   Written after the registered score was read. A second computation of the primary, then ways it could mislead."""
import sys

import numpy as np

d, starts = sys.argv[1], range(5810001, 5810025)
rows, within, means = [], [], []
for s in starts:
    y = np.load(f"{d}/family-{s}.npz")["acc"].astype(float)[:, 15:].mean(1)
    within.append(y.var(ddof=1)); means.append(y.mean())
    z = np.load(f"{d}/swap-{s}.npz"); q = z["acc"].astype(float)[:, :, :, 11:].mean(-1); act = z["act"]
    for (a, b), k, dis, tw in zip(z["pairs"], q, z["d"], z["twin"]):
        u = np.where(dis > .1)[0]
        miss = max(abs(act[tw[0][1]] - act[a])[u].max(), abs(act[tw[1][1]] - act[b])[u].max()) if len(u) else 0
        m = [((k[0, 0] - k[0, j]) + (k[1, j] - k[1, 0])) / 2 for j in range(6)]
        rows.append((s, y[a] - y[b], k[0, 0] - k[1, 0], m[1], m[2], m[3], m[4], m[5], len(u), miss))
r = np.array(rows); W = np.mean(within); T = W + max(np.var(means, ddof=1) - W / 32, 0); C = W / T
den = lambda r: (r[:, 1] * r[:, 2]).sum()
sh = lambda r, j: (r[:, j] * r[:, 1]).sum() / den(r)
ex = lambda r: sh(r, 4) - sh(r, 7)
g = np.random.default_rng(1); ids = np.array(list(starts))
def ci(f, r, n=4000):
    G = [r[r[:, 0] == s] for s in np.unique(r[:, 0])]
    b = [f(np.concatenate([G[i] for i in g.integers(0, len(G), len(G))])) for _ in range(n)]
    return f"{f(r):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
print(f"second computation: coverage {C:.3f}, group excess {ex(r):+.3f}, times coverage {ex(r) * C:+.3f}")
print("raw share of all forked units times coverage, nothing subtracted  ", ci(lambda q: sh(q, 4) * C, r))
lo = [ex(r[r[:, 0] != s]) * C for s in ids]; print(f"leaving out any one start: {min(lo):+.3f} to {max(lo):+.3f}")
print("pairs whose same-side donors match within .1 on every forked unit  ", (r[:, 9] <= .1).sum(), ci(ex, r[r[:, 9] <= .1]))
print("pairs with worse matches                                          ", (r[:, 9] > .1).sum(), ci(ex, r[r[:, 9] > .1]))
for lo_, hi_ in ((1, 1), (2, 2), (3, 4), (5, 8)):
    q = r[(r[:, 8] >= lo_) & (r[:, 8] <= hi_)]; print(f"{lo_} to {hi_} forked units, {len(q):3d} pairs: exchanged {sh(q, 4):+.2f}, same side {sh(q, 7):+.2f}, excess {ci(ex, q)}")
e = np.array([ex(r[r[:, 0] == s]) for s in ids]); print("group excess start by start", np.round(np.sort(e), 2).tolist())
t = np.array([sh(r[r[:, 0] == s], 3) - sh(r[r[:, 0] == s], 6) for s in ids]); print("top-unit excess start by start", np.round(np.sort(t), 2).tolist())
big = np.abs(r[:, 1]) > .05; x, y = r[big, 3] / r[big, 2], r[big, 6] / r[big, 2]
print(f"pairs with a gap over .05: {big.sum()}. One unit moves at least half the gap in {np.mean(x >= .5):.2f}, its same-side exchange in {np.mean(y >= .5):.2f}")
