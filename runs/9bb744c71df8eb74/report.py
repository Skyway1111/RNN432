"""When do two futures of one learner agree, and what measurable skill carries the finish time?"""
import sys
from pathlib import Path

import numpy as np

R = Path("results/experiments/lessons")
CAP = 24064
rng = np.random.default_rng(5723000)
DRAWS = rng.integers(0, 32, (4000, 32))


def hit(v):
    ok = v >= 0.75
    r = ok[..., :-2] & ok[..., 1:-1] & ok[..., 2:]
    return np.where(r.any(-1), (r.argmax(-1) + 1) * 512, CAP).astype(float)


def band(f):
    return np.percentile([f(k) for k in DRAWS], [2.5, 97.5])


def corr(x, y):
    return lambda k: np.corrcoef(x[k].ravel(), y[k].ravel())[0, 1]


def show(name, f):
    print(f"{name:46s} {f(np.arange(32)):7.3f}  [{band(f)[0]:.3f}, {band(f)[1]:.3f}]")


def held(X, y, within):
    """Ridge predictions for each held-out stream. Standardize and choose the penalty on the others."""
    X, y = (v.reshape(32, -1, v.shape[-1]) if v.ndim == 4 else v for v in (X, y))
    if within:
        X, y = X - X.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    X = X.reshape(32, -1, X.shape[-1])
    y = y.reshape(32, -1)
    def fit(a, b, l):
        m, s, c = a.mean(0), a.std(0) + 1e-9, b.mean()
        z = (a - m) / s
        w = np.linalg.solve(z.T @ z + l * np.eye(z.shape[1]), z.T @ (b - c))
        return lambda q: (q - m) / s @ w + c
    P, B = np.empty_like(y), np.empty_like(y)
    for i in range(32):
        tr = np.delete(np.arange(32), i)
        loss = []
        for l in (0.1, 1, 10, 100, 1000):
            e = 0
            for f in range(4):
                va, t2 = tr[f::4], np.setdiff1d(tr, tr[f::4])
                g = fit(X[t2].reshape(-1, X.shape[-1]), y[t2].ravel(), l)
                e += ((g(X[va].reshape(-1, X.shape[-1])) - y[va].ravel()) ** 2).sum()
            loss.append(e)
        l = (0.1, 1, 10, 100, 1000)[int(np.argmin(loss))]
        P[i] = fit(X[tr].reshape(-1, X.shape[-1]), y[tr].ravel(), l)(X[i])
        B[i] = y[tr].mean()
    e, s = ((y - P) ** 2).sum(1), ((y - B) ** 2).sum(1)
    return lambda k: 1 - e[k].sum() / s[k].sum()


def main(forks, skill):
    p, c = np.load(R / "panel.npz"), np.load(R / "continuation.npz")
    S = [np.load(skill / f"skill-{i}.npz") for i in p["index"]]
    names = list(S[0]["names"])
    acc = p["acc"][:, 0].mean(-2)
    new = hit(c["acc"].mean(-2))
    rel = np.stack([z["release"] for z in S])
    a8 = acc[..., 15, None]
    print("# 640 courses at 8192, predict the finish time with fresh batches, within start, held-out streams")
    show("accuracy", held(a8, new, True))
    for j, n in enumerate(names):
        show(n, held(rel[..., [j]], new, True))
    show("all revision measures", held(rel, new, True))
    show("accuracy + revision", held(np.concatenate([a8, rel], -1), new, True))
    if not all((forks / f"fork-{i}.npz").exists() for i in p["index"]):
        return
    F = [np.load(forks / f"fork-{i}.npz") for i in p["index"]]
    T = np.stack([z["clock"] for z in F]).astype(float)
    ages = list(F[0]["ages"])
    print("\n# 64 ordinary runs. Agreement of two futures from one state")
    old, cont = hit(acc[:, 0]), new[:, 0]
    for a, t in [*enumerate(ages), (None, 8192)]:
        x, y = (T[:, a, :, 0], T[:, a, :, 1]) if a is not None else (old, cont)
        d = abs(x - y)
        show(f"step {t}: correlation of finish times", corr(x, y))
        print(f"    median gap {np.median(d):.0f}, mean gap {d.mean():.0f}, sd of finish {np.r_[x, y].std():.0f}, misses {np.mean(np.r_[x, y] == CAP):.3f}")
    print("\n# What the state shows at the fork. Held-out R2 for the mean finish time of its two futures")
    ordv = np.stack([z["ordinary"] for z in S])
    for a, t in [*enumerate(ages), (None, 8192)]:
        if t == 0:
            continue
        y = T[:, a].mean(-1) if a is not None else (old + cont) / 2
        q = acc[:, 0, :, t // 512 - 1, None]
        v = ordv[:, :, list(S[0]["steps"]).index(t)]
        print(f"step {t}: mean accuracy {q.mean():.3f}, " + ", ".join(f"{n} {m:.3f}" for n, m in zip(names, v.mean((0, 1)))))
        show("    squared correlation of accuracy", lambda k: corr(q[..., 0], y)(k) ** 2)
        show("    accuracy", held(q, y, False))
        show("    revision", held(v, y, False))
        show("    accuracy + revision", held(np.concatenate([q, v], -1), y, False))


main(Path(sys.argv[1]), Path(sys.argv[2]))
