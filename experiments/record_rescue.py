"""Do the comparison neurons carry a new record's full effect on later choices?
Finding: research/findings/rescue.md
"""
import numpy as np
import torch as th

from az.model import load, trace
from experiments.reversal_gates import secant

COMPARATORS = [7, 6, 1, 8]
BEST_FOUR = {"example": [0, 2, 7, 9], "s1": [2, 8, 12, 14]}  # selected on 432402


def pairs(n, seed, blocked):
    rng = np.random.default_rng(seed)
    rows, left = [], n
    while left:
        x = rng.standard_normal((left, 10))
        rows.append(x[(x > 0).sum(1) >= 2])
        left -= len(rows[-1])
    x = np.vstack(rows)
    i = np.arange(n)
    t = np.sort(rng.integers(3, 8, n))
    a = rng.integers(1, t)
    b = rng.integers(0, a)
    s, m = np.partition(x, -2, axis=1)[:, -2:].T
    r = np.empty_like(x)
    r[i, a], r[i, t] = m, s
    r[(np.arange(10) != a[:, None]) & (np.arange(10) != t[:, None])] = x[x < s[:, None]]
    if blocked:
        r[i, b] = m + (m - s)
    d = r.copy()
    d[i, a], d[i, t] = s, m
    return r, d, a, t


def forward(w, x):
    logits, pre, _ = trace(w, th.from_numpy(x))
    return logits.numpy(), pre.numpy()


def calibrate(name, w):
    x = np.random.default_rng(432401).standard_normal((8192, 10))
    h = forward(w, x)[1][:, 4:9].clip(min=0).reshape(-1, 16)
    scale = np.sqrt((h**2).mean(0))
    if name == "example":
        return scale, np.eye(16)[:, COMPARATORS]
    roles = []
    for k in range(4, 9):
        seen = x[:, :k+1]
        s, m = np.partition(seen, -2, axis=1)[:, -2:].T
        omit = [np.delete(seen, k-j, axis=1).max(1) for j in (1, 2)]
        top = np.column_stack([m, *omit, s])
        roles.append((top.clip(min=0) - x[:, k, None]).clip(min=0))
    targets = np.stack(roles, axis=1).reshape(-1, 4)
    return scale, np.linalg.qr(np.linalg.lstsq(h / scale, targets, rcond=None)[0])[0]


def length(v):
    return np.linalg.norm(v, axis=1, keepdims=True)


def ratio(x, y):
    q = x.sum() / y.sum()
    se = (x - q * y).std(ddof=1) / (y.mean() * np.sqrt(len(y)))
    return f"{q:.5f}±{1.96*se:.5f}"


def evaluate(name, w, scale, basis, n, seed, blocked=False, pooled=None):
    r, d, a, t = pairs(n, seed, blocked)
    i = np.arange(n)
    lr, zr = forward(w, r)
    ld, zd = forward(w, d)
    hr, hd = (z[i, t+1].clip(min=0) / scale for z in (zr, zd))
    delta = hr - hd
    raw = delta @ basis @ basis.T
    patch = (hd + raw).clip(min=0) - hd
    if pooled is None and name == "example":
        direction = (patch / length(patch)).mean(0)
        return direction / np.linalg.norm(direction)

    def margin(z):
        return z[i, a] - z[i, t]

    def replay(change):
        h = (hd + change) * scale
        for j in range(5, 10):
            keep = t+1 < j
            h[keep] = (h[keep] @ w.Wh.T + w.Wi * d[keep, j, None]).clip(min=0)
        return h @ w.Wo.T

    np.testing.assert_allclose(replay(delta), lr, atol=1e-9)
    gap = margin(lr - ld)
    pred = lr.argmax(1)
    changed = pred != ld.argmax(1)
    wrong = changed & (pred != r.argsort(1)[:, -2])
    print(f"{name} seed={seed} blocked={blocked} n={n} clipped={((hd+raw)<0).any(1).mean():.5f}")

    def score(label, change):
        z = replay(change)
        recovered = z.argmax(1) == pred
        error = margin(z - lr)
        sign = np.mean(margin(z - ld) * (1 if blocked else -1) > 0)
        print(f" {label:10} Q={ratio(gap**2-error**2, gap**2)} sign={sign:.5f} "
              f"overshoot={(gap*error>0).mean():.5f} restore={recovered[changed].mean():.5f} "
              f"wrong={recovered[wrong].sum()}/{wrong.sum()}")

    score("matched", patch)
    score("best4", delta * np.isin(np.arange(16), BEST_FOUR[name]))
    size = length(patch)
    score("same_norm", delta * (size / length(delta)))
    if name == "example":
        u = pooled * size
        score("pooled", np.where(hd + u < 0, -u, u))
    else:
        score("unclipped", raw)
    rng = np.random.default_rng(432404)
    loss = np.zeros(n)
    for _ in range(16):
        u = rng.standard_normal((n, 4)) @ basis.T
        u *= size / length(u)
        loss += margin(replay(np.where(hd + u < 0, -u, u)) - lr)**2 / 16
    print(" reflected random Q=" + ratio(gap**2-loss, gap**2))

    # Propagate the actual R-D difference, retaining both endpoints' suffix gates.
    g = w.Wo[a] - w.Wo[t]
    for j in range(9, 4, -1):
        keep = t+1 < j
        g[keep] = (g[keep] * secant([zr[keep, j], zd[keep, j]])) @ w.Wh
    g *= scale
    np.testing.assert_allclose((delta*g).sum(1), gap, atol=1e-9)
    print(" projected share=" + ratio((raw*g).sum(1)*gap, gap**2),
          "per unit", np.round(gap @ (delta*g) / (gap @ gap), 4))


if __name__ == "__main__":
    print("Q and signed share with paired 95% half-widths. RMS and roles on 432401, controls on 432402.")
    for name in BEST_FOUR:
        w = load(name)
        args = name, w, *calibrate(name, w)
        pooled = evaluate(*args, 1024, 432402) if name == "example" else None
        for seed in (432403, 607306):
            for blocked in (False, True):
                evaluate(*args, 16384, seed, blocked, pooled)
