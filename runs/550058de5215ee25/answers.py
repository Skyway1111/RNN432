"""usage: answers.py LIVES AGE [AGE ...]   What in a network's answers at one age predicts its later accuracy, across unrelated starts?"""
import re
import sys
from pathlib import Path

import numpy as np

AGES = (1024, 2048, 4096, 6144, 8192, 12288)
N = 6000


def load(d):
    P = sorted(Path(d).glob("lives-*.npz"), key=lambda p: int(re.findall(r"-(\d+)\.", p.name)[0]))
    Z = [np.load(p) for p in P]
    A = np.concatenate([z["acc"] for z in Z]).astype(float)
    return np.concatenate([z["W"] for z in Z]), A, A[:, 23:32].mean(1), np.repeat(np.arange(len(P)), 16)


def describe(W, x):
    """Averages of the answers, by which position holds the largest and second largest input."""
    o = x.argsort(1)
    M, S = o[:, -1], o[:, -2]
    cell = M * 10 + S
    C = np.zeros((100, len(x)), "f")
    C[cell, np.arange(len(x))] = 1
    C = C[[p * 10 + q for p in range(10) for q in range(10) if p != q]]
    C /= C.sum(1, keepdims=True)
    T = np.eye(10, dtype="f")[S]
    out = {k: [] for k in ("accuracy by cell", "loss by cell", "answers given", "scores by cell", "linear map")}
    for w in W:
        a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
        h = np.zeros((len(x), 16), "f")
        for t in range(10):
            h = np.maximum(h @ R.T + x[:, t, None] * a, 0)
        z = h @ O.T
        z -= z.mean(1, keepdims=True)
        e = np.exp(z - z.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        g = np.eye(10, dtype="f")[z.argmax(1)]
        out["accuracy by cell"].append(C @ (g * T).sum(1))
        out["loss by cell"].append(C @ -np.log((p * T).sum(1) + 1e-9))
        out["answers given"].append((C @ p).ravel())
        out["scores by cell"].append((C @ (z / z.std())).ravel())
        out["linear map"].append((x.T @ z / len(x) / z.std()).ravel())
    return {k: np.array(v, float) for k, v in out.items()}


def held(X, y, g, k=8):
    """Held-out R2 of ridge regression, whole data streams held out, penalty chosen inside the training folds."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    f, p, L = g % k, np.zeros(len(y)), 10.0 ** np.arange(0, 6.1, 0.5)
    for i in range(k):
        tr, te = f != i, f == i
        q, m = X[tr].mean(0), y[tr].mean()
        U, s, V = np.linalg.svd(X[tr] - q, full_matrices=False)
        c = U.T @ (y[tr] - m)
        # Generalized cross-validation picks the penalty from the training part alone.
        gcv = [(((y[tr] - m) - U @ (s**2 / (s**2 + l) * c)) ** 2).sum() / (1 - (1 + (s**2 / (s**2 + l)).sum()) / tr.sum()) ** 2 for l in L]
        l = L[int(np.argmin(gcv))]
        p[te] = m + (X[te] - q) @ (V.T @ (s / (s**2 + l) * c))
    return 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), p


if __name__ == "__main__":
    W, A, F, g = load(sys.argv[1])
    x = np.random.default_rng(5830600).standard_normal((N, 10)).astype("f")
    print(len(F), "lives, later accuracy", F.mean().round(3), "sd", F.std().round(4))
    for t in map(int, sys.argv[2:]):
        D = describe(W[:, AGES.index(t)], x)
        r = {"accuracy": held(np.vander(A[:, t // 512 - 1], 4)[:, :3], F, g)[0], **{k: held(v, F, g)[0] for k, v in D.items()}}
        r["all together"], p = held(np.concatenate([v / np.sqrt(v.shape[1]) for v in [(u - u.mean(0)) / (u.std(0) + 1e-6) for u in D.values()]], 1), F, g)
        print(t, "held-out R2:", ", ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
