"""usage: forward.py LIVES FIRST_BLOCK [LAST_BLOCK]   One number read from the answers: how much earlier inputs raise the scores of later positions.

Regress nothing. For centered scores z and standard normal inputs x take E[x_j z_i] over the standard deviation of all scores,
and average over the 45 pairs in which input j comes before position i."""
import sys

import numpy as np

UP = np.triu_indices(10, 1)


def lift(W, rows=4000, seed=1):
    """Mean effect of earlier inputs on later positions, of later inputs on earlier positions, and share of nonlinear variance."""
    x = np.random.default_rng(seed).standard_normal((rows, 10)).astype("f")
    out = []
    for w in np.asarray(W, "f"):
        a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
        h = np.zeros((rows, 16), "f")
        for t in range(10):
            h = np.maximum(h @ R.T + x[:, t, None] * a, 0)
        z = h @ O.T
        z -= z.mean(1, keepdims=True)
        N = x.T @ z / rows / z.std()
        out.append((N[UP].mean(), N.T[UP].mean(), 1 - (N**2).sum() / 10))
    return np.array(out)


if __name__ == "__main__":
    from answers import AGES, load

    W, A, F, g = load(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    i = (g >= lo) & (g < hi)
    W, A, F, g = W[i], A[i], F[i], g[i]
    u = np.unique(g)
    k = np.random.default_rng(5839100).integers(0, len(u), (2000, len(u)))
    at = [np.flatnonzero(g == q) for q in u]
    c = lambda x, y: np.corrcoef(x, y)[0, 1]
    print(len(F), "lives. correlation with later accuracy, 95% over data streams")
    for j, t in enumerate(AGES[:5]):
        L, acc = lift(W[:, j]), A[:, t // 512 - 1]
        b = np.quantile([c(L[q, 0], F[q]) for q in (np.concatenate([at[m] for m in r]) for r in k[:500])], [0.025, 0.975])
        res = lambda v: v - np.polyval(np.polyfit(acc, v, 2), acc)
        print(f"  {t:6d}  earlier on later {c(L[:, 0], F):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}]   later on earlier {c(L[:, 1], F):+.2f}   nonlinear share {c(L[:, 2], F):+.2f}   accuracy {c(acc, F):+.2f}   earlier on later beyond accuracy {c(res(L[:, 0]), res(F)):+.2f}   sd {L[:, 0].std():.4f}")
