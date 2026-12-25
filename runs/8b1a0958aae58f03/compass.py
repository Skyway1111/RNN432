"""Each network's own direction to wealth, and how far it carries to other data."""
import sys

import numpy as np

z = np.load(sys.argv[1])
S, c = z["S"], z["curves"]
# The shakes are rebuilt from their seed, exactly as in shake.py.
D = np.random.default_rng(5795000).standard_normal((8, 2, 1024, 432)).astype("f")
D *= 0.04 * np.linalg.norm(S[:, 0], axis=1)[:, None, None, None] / 432**0.5
D[:, :, 0] = 0
D = D.astype(float)
steps = 4096 + 512 * (np.arange(c.shape[-1]) + 1)
L = c[..., steps >= 12288].mean(-1).astype(float)


def ridge(X, y, lam):
    m = y.mean()
    return np.linalg.solve(X.T @ X + lam * len(X) * X.var() * np.eye(432), X.T @ (y - m)), m


def held(X, y, lam, folds=8):
    f, p = np.arange(len(y)) % folds, np.empty(len(y))
    for k in range(folds):
        b, m = ridge(X[f != k], y[f != k], lam)
        p[f == k] = m + X[f == k] @ b
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


if __name__ == "__main__":
    out = []
    print("net  wealth   spread of shaken copies   direction read on held-out shakes (R2), streams 1, 2   used on the other stream (r)   agreement of the two directions   by matrix: input, recurrent, output")
    for n in range(len(S)):
        r, B = [], []
        for s in range(2):
            X, y = D[n, s], L[n, s]
            lam = max((0.03, 0.1, 0.3, 1.0, 3.0, 10.0), key=lambda l: held(X, y, l))
            r.append(held(X, y, lam))
            B.append(ridge(X, y, lam)[0])
        cross = [np.corrcoef(D[n, 1 - s] @ B[s], L[n, 1 - s])[0, 1] for s in range(2)]
        X, y = D[n].reshape(-1, 432), (L[n] - L[n].mean(1, keepdims=True)).ravel()
        b = ridge(X, y, max((0.03, 0.1, 0.3, 1.0, 3.0), key=lambda l: held(X, y, l)))[0]
        out.append(b)
        e = b ** 2 / (b ** 2).sum()
        print(f"{n}    {L[n].mean():.3f}    {L[n].std(1).mean():.4f}                    {r[0]:.2f} {r[1]:.2f}                                            {cross[0]:.2f} {cross[1]:.2f}                         {B[0] @ B[1] / np.linalg.norm(B[0]) / np.linalg.norm(B[1]):.2f}                           {e[:16].sum():.2f} {e[16:272].sum():.2f} {e[272:].sum():.2f}")
    np.save(sys.argv[2], np.array(out))
