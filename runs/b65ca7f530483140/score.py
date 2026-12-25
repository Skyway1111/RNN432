"""usage: score.py DIR FIRST LAST   Score the exchanges, the coverage of the spread and the shakes. Prints every endpoint in the plan."""
import sys

from common import late, np
from swap import ARMS

DRAWS = 10000


def load(d, starts):
    fam = [late(np.load(f"{d}/family-{s}.npz")["acc"]) for s in starts]
    Z = [np.load(f"{d}/swap-{s}.npz") for s in starts]
    return np.stack(fam), Z


def share(m, g0, g1, w):
    """Part of a pair's later difference that follows the exchange. The gap on future 0 stands in for the gap, so noise is not shared."""
    return (w[:, None] * m * g0).sum((-2, -1)) / (w[:, None] * g1 * g0).sum((-2, -1))


def main(d, first, last):
    starts = range(first, last + 1)
    Y, Z = load(d, starts)
    n = len(starts)
    g = np.random.default_rng(5809900)
    K = np.stack([np.bincount(k, minlength=n) for k in g.integers(0, n, (DRAWS, n))]).astype(float)
    ones = np.ones(n)
    show = lambda v, b, f="{:+.3f}": f"{f.format(v)} [{f.format(np.percentile(b, 2.5))}, {f.format(np.percentile(b, 97.5))}]"

    within = Y.var(1, ddof=1)
    k = Y.shape[1]

    def spread(w):
        W = (w * within).sum(-1) / w.sum(-1)
        M = Y.mean(1)
        mu = (w * M).sum(-1) / w.sum(-1)
        B = (w * (M - mu[..., None]) ** 2).sum(-1) / (w.sum(-1) - 1)
        return W, W + np.maximum(B - W / k, 0)

    W, T = spread(ones)
    Wb, Tb = spread(K)
    print(f"{n} fresh starts, {k} siblings each. Later accuracy {Y.mean():.3f}, standard deviation {T ** 0.5:.4f} between networks, {W ** 0.5:.4f} between siblings")
    print(f"siblings cover this share of the variance between networks   {show(W / T, Wb / Tb)}")

    L = np.stack([late(z["acc"]) if z["acc"].ndim == 2 else z["acc"][..., -9:].mean(-1) for z in Z]).astype(float)
    g0 = np.stack([[Y[i][a] - Y[i][b] for a, b in z["pairs"]] for i, z in enumerate(Z)])
    g1 = L[:, :, 0, 0] - L[:, :, 1, 0]
    dis = np.stack([z["d"] for z in Z])
    size = (dis > 0.1).sum(-1)
    print(f"\n{g0.size} random pairs. Gap repeats across futures r = {np.corrcoef(g0.ravel(), g1.ravel())[0, 1]:.3f}. Forked units per pair {np.bincount(size.ravel()).tolist()}, mean {size.mean():.2f}")
    print("share of a pair's later difference that follows the exchanged units, 95% over starts        mean accuracy change")
    S, B = {}, {}
    for j, name in enumerate(ARMS[1:], 1):
        m = ((L[:, :, 0, 0] - L[:, :, 0, j]) + (L[:, :, 1, j] - L[:, :, 1, 0])) / 2
        S[name], B[name] = share(m, g0, g1, ones), np.array([share(m, g0, g1, w) for w in K])
        harm = (L[:, :, :, j] - L[:, :, :, 0]).mean((1, 2))
        print(f"  {name:20s} {show(S[name], B[name])}      {show(harm.mean(), (K @ harm) / n)}")
    print("excess over the same-side exchange")
    for a in ("top", "group"):
        e, b = S[a] - S[f"{a}, same side"], B[a] - B[f"{a}, same side"]
        print(f"  {a:20s} {show(e, b)}")
        print(f"    times coverage, share of the variance between networks   {show(e * W / T, b * Wb / Tb)}")
    print(f"  group minus calm     {show(S['group'] - S['calm units'], B['group'] - B['calm units'])}")

    try:
        V = np.array([late(np.load(f"{d}/shake-{s}.npz")["acc"]).var(ddof=1) for s in starts])
        print(f"\nshakes of 4% at 4,096, variance over the variance between networks   {show(V.mean() / T, (K @ V) / n / Tb, '{:.3f}')}   per start {np.round(np.sort(V / T), 3).tolist()}")
    except FileNotFoundError:
        print("\nno shakes")

    from common import activity

    auc = {}
    for s in starts:
        z = np.load(f"{d}/family-{s}.npz")
        if "s8192" not in z.files:
            return
        a = {t: activity(z[f"s{t}"][:, 0]) for t in (4096, 6144, 8192)}
        for u in range(16):
            q = a[8192][:, u] < 0.9
            if 4 <= q.sum() <= len(q) - 4:
                for t in (4096, 6144):
                    p, r = a[t][:, u], q.sum()
                    auc.setdefault(t, []).append(((p[~q][:, None] > p[q]).mean() + 0.5 * (p[~q][:, None] == p[q]).mean()))
    for t, v in auc.items():
        print(f"side at 8,192 read from the same unit's on-share at {t}: mean AUC {np.mean(v):.3f} over {len(v)} divided units")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
