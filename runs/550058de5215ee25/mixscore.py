"""usage: mixscore.py DIR   Is a gap between two siblings carried by a few groups of weights, by many that add up, or by their combination?"""
import sys
from pathlib import Path

import numpy as np

np.set_printoptions(precision=2, suppress=True, linewidth=200)


def ridge(X, y, lam):
    m, q = y.mean(), X.mean(0)
    return m, q, np.linalg.solve((X - q).T @ (X - q) + lam * np.eye(X.shape[1]), (X - q).T @ (y - m))


def held(X, y, pairs, k=8):
    """Held-out R2. Mirror images stay in one fold."""
    f = np.random.default_rng(0).permutation(pairs.max() + 1)[pairs] % k
    best = -9.0
    for lam in (1, 3, 10, 30, 100, 300, 1000):
        p = np.zeros(len(y))
        for i in range(k):
            m, q, b = ridge(X[f != i], y[f != i], lam)
            p[f == i] = m + (X[f == i] - q) @ b
        best = max(best, 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return best


def families(folder):
    """Per family: gap, sd of mixtures, held-out R2 of a sum, effects over gap, largest effect, effective number, odd share, unbiased share of a sum."""
    out = []
    for s in sorted({p.stem.split("-")[1] for p in Path(folder).glob("mix-*.npz")}):
        Z = [np.load(p) for p in sorted(Path(folder).glob(f"mix-{s}-*.npz"))]
        M, F = np.concatenate([z["M"] for z in Z]).astype(float), np.concatenate([z["F"] for z in Z]).astype(float)
        lo, hi = F[M.sum(1) == 0].mean(), F[M.sum(1) == 48].mean()
        i = (M.sum(1) > 0) & (M.sum(1) < 48)
        M, F, gap = M[i], F[i], hi - lo
        key = {}
        pair = np.array([key.setdefault(tuple(min(m.tolist(), (1 - m).tolist())), len(key)) for m in M])
        b = np.linalg.lstsq(np.c_[np.ones(len(M)), M], F, rcond=None)
        res = F - np.c_[np.ones(len(M)), M] @ b[0]
        se2 = (res**2).sum() / (len(F) - 49) * 4 / len(F)
        e = b[0][1:] / gap
        v = np.maximum(e**2 - se2 / gap**2, 0)  # squared effects without sampling noise
        X = 2 * M - 1
        # Mirror images: main effects change sign, pair effects do not.
        d = {k: F[pair == k] for k in range(pair.max() + 1)}
        odd = np.mean([(q[0] - q[1]) ** 2 / 4 for q in d.values() if len(q) == 2])
        even = np.var([(q[0] + q[1]) / 2 for q in d.values() if len(q) == 2])
        # Unbiased share of a sum: only the half difference of mirror images can hold main effects.
        two = [k for k, q in d.items() if len(q) == 2]
        D = np.array([(F[pair == k][0] - F[pair == k][1]) / 2 for k in two])
        XD = np.array([X[pair == k][0] for k in two])
        rest = ((D - XD @ np.linalg.lstsq(XD, D, rcond=None)[0]) ** 2).sum() / (len(D) - XD.shape[1])
        fair = ((D**2).mean() - rest) / (odd + even)
        out.append([gap, F.std(), held(X, F, pair), e.sum(), np.sort(np.abs(e))[::-1][0], v.sum() ** 2 / (v**2).sum(), odd / (odd + even), fair])
        print(f"{s}: gap {gap:+.3f}, {len(F)} mixtures mean {F.mean():.3f} (ends {lo:.3f}, {hi:.3f}) sd {F.std():.3f} | group effects add to {e.sum():.2f} of the gap, largest {np.sort(np.abs(e))[::-1][:4]}, se {np.sqrt(se2) / gap:.2f}, effective number {out[-1][5]:.1f} | held-out R2 of a sum {out[-1][2]:.2f} | unbiased share of a sum {fair:.2f} | odd share {out[-1][6]:.2f}")
    return np.array(out)


if __name__ == "__main__":
    out = families(sys.argv[1])
    print("means: gap, sd of mixtures, held-out R2 of a sum, effects over gap, largest, effective number, odd share, unbiased share of a sum\n", np.mean(out, 0))
