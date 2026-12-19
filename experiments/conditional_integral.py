"""Separate the value of one line integral from the rule used on the remaining inputs.
Finding: research/angles/strata.md
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import betaincinv, ndtr, ndtri

from az import field, panel
from az.estimators import lattice, refine
from az.model import SAMPLE_OPS
from experiments import gap_lines

FILE = Path(__file__).resolve().parents[1] / "results/experiments/conditional_integral.npz"
START = 32
LEVELS = (1, 4, 16, 64)
BUDGET = 2_160_000
HISTORY_COST = 720
REPS = 4
H = 5.5
TOP = ndtr(H)
ROLES = np.array([(a, b, k) for i, j, k in combinations(range(10), 3) for a, b in ((i, j), (j, i))], np.int32)
R = len(ROLES)
TYPES = ("raw", "single", "joint")


def design(n, kind, rng):
    if kind == "raw":
        return rng.random((10, R * n))
    # First assign each coordinate's n bins once to each placement.
    cell = np.arange(n)
    c = rng.permuted(np.broadcast_to(cell, (10, R, n)), axis=2)
    if kind == "joint" and n > 1:
        # Use one full product over the coarse bins of gap, split, fourth.
        axes = [np.arange(a, n.bit_length() - 1, 3) for a in (2, 0, 1)]
        used = []
        for j, bits in enumerate(axes):
            p = np.zeros(n, int)
            for digit in bits:
                p = 2 * p + ((cell >> digit) & 1)
            p = p ^ rng.integers(1 << len(bits), size=(R, 1))
            if len(bits):
                used.append(1 << bits[0])
            c[j] = np.argsort(np.argsort(p * n + c[j], axis=1), axis=1)
        if n >= 16:
            pool = [v for v in range(1, n) if v not in used]
            masks = rng.permuted(np.broadcast_to(pool, (R, len(pool))), axis=1)[:, :7]
            for j in range(7):
                parity = np.bitwise_count(masks[:, j : j + 1] & cell).astype(int) % 2
                parity ^= rng.integers(2, size=(R, 1))
                c[j + 3] = np.argsort(np.argsort(parity * n + c[j + 3], axis=1), axis=1)
    sub = rng.permuted(np.broadcast_to(np.arange(R)[None, :, None], c.shape), axis=1)
    u = (c + (np.take_along_axis(sub, c, axis=2) + rng.random(c.shape)) / R) / n
    return u.reshape(10, -1)


def histories(n, kind, rng, *, top=TOP):
    u = design(n, kind, rng)
    idx = np.repeat(ROLES, n, axis=0)
    f = refine.fourth(u[0])
    d = 1 - np.sqrt(1 - u[1])
    v = (1 - d) * u[2]
    size = np.stack([v, d, 1 - v - d], 1)
    x = refine.fill_ranks(idx, u.T, f, d, v)
    perm = rng.permutation(len(x))
    return ndtri(x[perm] * top), idx[perm], size[perm]


def eight(pair, x, idx, q, rng):
    a, b, k = idx.T
    rows = np.arange(len(k))
    u = ndtr(x[rows, k])
    start = np.c_[u, ndtr(x[rows, b]), ndtr(x[rows, a])]
    count = np.ones_like(q, dtype=int)
    for _ in range(5):
        priority = q * q / (count * (count + 1))
        count[rows, priority.argmax(1)] += 1
    i, j = np.divmod(np.repeat(np.arange(len(q) * 3), count.ravel()), 3)
    rank = np.arange(len(i)) - (np.cumsum(count.ravel()) - count.ravel()).reshape(q.shape)[i, j]
    mass = q[i, j] / count[i, j]
    pts = x[i].copy()
    pts[np.arange(len(i)), k[i]] = ndtri(start[i, j] + (rank + rng.random(len(i))) * mass * (TOP - u[i]))
    y, t = panel.choices(pair, pts)
    np.testing.assert_array_equal(t, idx[i, np.array([1, 2, 0])[j]])
    cost = 2048 + (HISTORY_COST + 304 + 288 * (k - 2) + 8 * (240 + 288 * (9 - k))).astype(np.int64).sum()
    assert cost <= BUDGET * (len(k) // R)
    return ((y == t) * mass).reshape(len(pair), len(x), 8).sum(2)


def shift(pair, n, rng):
    # Kronecker rule with one random shift, exact third-order quantiles.
    m = int(np.sqrt(n))
    i = np.arange(720 * n)
    z = (i[:, None] * lattice.roberts(10) + rng.random(10)) % 1
    t = betaincinv(8, 3, ((i % n) // m + z[:, 0]) / m)
    a = t + (1 - t) * np.sqrt(((i % m) + z[:, 1]) / m)
    b = t + (a - t) * z[:, 9]
    x = np.empty_like(z)
    fams = np.array(lattice.FAMS)[i // n]
    x[i[:, None], fams] = np.stack([a, b, t], 1)
    x[i[:, None], lattice.FREE[i // n]] = t[:, None] * z[:, 2:9]
    y, target = panel.choices(pair, ndtri(np.pad(x, ((0, -len(x) % 32), (0, 0)), constant_values=0.5)))
    np.testing.assert_array_equal(target[: len(i)], fams[:, 1])
    return (y[:, : len(i)] == target[: len(i)]).mean(1)


def one(pair, b, rep, n):
    """Store five estimates, then uncapped joint probability, two residuals and four work counters."""
    values = np.zeros((2, 12))
    cap = BUDGET * n
    setup = refine.SETUP + HISTORY_COST * R * n
    for j, kind in enumerate(TYPES):
        rng = np.random.default_rng([5160400 + j, b, rep, n])
        x, idx, q = histories(n, kind, rng)
        if kind == "joint":
            z = eight(pair, x, idx, q, np.random.default_rng([5160403, b, rep, n]))
            values[:, 3] = z.mean(1)
            values[:, 4] = shift(pair, n, np.random.default_rng([5160404, b, rep, n]))
        for s, w in enumerate(pair):
            o = refine.sweep(field.unpack(w, 16, 10), x, idx, H)
            work = setup + np.cumsum(o[:, 3])
            done = np.searchsorted(work, cap, side="right")
            assert done > 0 and (o[:, 3] > 0).all()
            hit = o[:, :3].sum(1)
            values[s, j] = hit[:done].mean()
            if kind == "joint":
                values[s, 5:] = (
                    hit.mean(),
                    (hit * (1 - hit)).mean(),
                    ((z[s] - hit) ** 2).mean(),
                    work[-1],
                    done,
                    setup + o[:, 4].sum(),
                    o[:, 5].mean(),
                )
    return values


def verify(raw, full):
    weights = np.stack([gap_lines.perturbed(panel.terminals(), 1, s) for s in range(2)], 1)
    for i in range(len(raw)) if full else [0, 32]:
        b = START + i
        for rep in range(REPS if full else 1):
            for j, n in enumerate(LEVELS):
                observed = raw[i, rep, j]
                np.testing.assert_allclose(one(weights[b], b, rep, n), observed, rtol=0, atol=1e-10)
                if np.any(observed[:, 9] < R * n) or (i == 0 and rep == 0):
                    rng = np.random.default_rng([5160402, b, rep, n])
                    x, idx, _ = histories(n, "joint", rng)
                    for s, w in enumerate(weights[b]):
                        out = refine.sweep(
                            field.unpack(w, 16, 10),
                            x,
                            idx,
                            H,
                            n * BUDGET - refine.SETUP - HISTORY_COST * len(x),
                        )
                        done = np.count_nonzero(out[:, 3])
                        assert observed[s, 9] == done
                        np.testing.assert_allclose(
                            out[:done, :3].sum(1).mean(), observed[s, 2], rtol=0, atol=1e-12
                        )
        print("verified", 2160000 + b, flush=True)


def values(raw, p):
    p = p[:, None, None, :]
    v = p * (1 - p) * gap_lines.N / (gap_lines.N - 1)
    cost = np.array(LEVELS)[:, None] * BUDGET
    iid = v / (cost // SAMPLE_OPS)
    loss = (raw[..., :6] - p[..., None]) ** 2 - v[..., None] / gap_lines.N
    inside = raw[..., 6:8] / (R * np.array(LEVELS)[:, None, None])
    stats = np.concatenate((loss, inside, np.broadcast_to(iid[..., None], loss[..., :1].shape)), axis=-1)
    return stats.mean(1)


def project(stats):
    a = stats[..., :8] / stats[..., 8:]
    return np.concatenate((a, a[..., 2:3] - a[..., [3, 4, 1, 0]], a[..., 7:8] - a[..., 6:7]), axis=-1)


def intervals(obs, samples, ix):
    ix = np.array(ix)
    z = obs[..., ix]
    b = samples[..., ix]
    sd = b.std(0, ddof=1)
    q = np.quantile(np.max(np.abs((b - z) / sd), axis=(1, 2, 3)), 0.95)
    return z - q * sd, z + q * sd


def score(raw, start=START):
    with np.load(gap_lines.FILE) as z:
        p = z["hits"][1, :, start : start + len(raw)].sum(-1).T / gap_lines.N
    a = values(raw, p)
    print("Registered development study, first index", start, "starts", len(raw), "layouts", REPS)
    rep = np.random.default_rng(5160500).multinomial(
        len(raw), np.full(len(raw), 1 / len(raw)), size=20000
    ) / len(raw)
    est = project(a.mean(0))
    boot = project((rep @ a.reshape(len(a), -1)).reshape(len(rep), *a.shape[1:]))
    print(
        "Cap(M) noise  raw    single  joint  points lattice uncapped one-X eight-X   work mean/max   stops min done"
    )
    for k, n in enumerate(LEVELS):
        for s in range(2):
            t = raw[:, :, k, s, :]
            work = t[..., 8] / (n * BUDGET)
            done = t[..., 9] / (n * R)
            print(
                f"{n * BUDGET / 1e6:6.2f} {gap_lines.SCALES[s]:.3f}",
                " ".join(f"{v:6.4f}" for v in est[k, s, :8]),
                f" {work.mean():.3f} {work.max():.3f} {(done < 1).sum():5d} {done.min():.4f}",
            )
    print(
        "One-X and eight-X are the extra variance on fixed histories vs unlimited joint. Differences use full iid units."
    )
    print("Joint 95% bands across scales and budgets within family.")
    for name, ix in [
        ("joint", [2]),
        ("extra vs eight and difference from one", [7, 12]),
        ("joint - eight, joint - lattice", [8, 9]),
        ("joint - single", [10]),
        ("joint - raw", [11]),
    ]:
        lo, hi = intervals(est, boot, ix)
        print(name)
        for j, q in enumerate(ix):
            for s in range(2):
                print(
                    q,
                    gap_lines.SCALES[s],
                    " ".join(
                        f"{t:.4f}[{l:.4f},{u:.4f}]" for t, l, u in zip(est[:, s, q], lo[:, s, j], hi[:, s, j])
                    ),
                )
    print("Mean signed errors, raw single joint points lattice")
    print((raw[..., :5] - p[:, None, None, :, None]).mean((0, 1)).round(6))
    print("Max dense charge ratio without stopping")
    print((raw[..., 10].max((0, 1)) / (BUDGET * np.array(LEVELS)[:, None])).round(4))


if __name__ == "__main__":
    with np.load(FILE) as saved:
        raw = saved["values"]
    assert raw.shape == (192 - START, REPS, len(LEVELS), 2, 12)
    if "--verify" in sys.argv or "--verify-all" in sys.argv:
        verify(raw, "--verify-all" in sys.argv)
    score(raw)
