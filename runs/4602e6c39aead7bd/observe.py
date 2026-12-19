"""Independent held Gaussian truth and iid controls. Run only after locking forecasts."""

import ctypes as ct
import sys
from time import process_time

import gap
import numpy as np
from panels import (
    CAPS,
    CLEAN_REF,
    HIGH_STRATA,
    NC,
    NH_DIAG,
    OUT,
    REF,
    ROOT,
    ROOTSEED,
    SPARSE_REPS,
    STRATA,
    I,
    N,
    bases,
    digest,
    models,
    panel,
    ptr,
    sample,
    unpack,
)
from predict import CONDITIONAL, conditional, high_rays, oriented, placements, targeted
from scipy.special import ndtr, ndtri

SPARSE = ct.CDLL(str(ROOT / ".cache/old/.cache/fair.so")).samples
SPARSE.argtypes = [ptr, ptr, I, I, ptr]
SPARSE.restype = I


def sparse(w, budget, seed, check=False):
    v = gap.pack(unpack(w))
    n = 4608
    while True:
        x = np.random.default_rng(seed).standard_normal((n, 10))
        out = np.empty((n, 2), np.int32)
        size = SPARSE(v.ctypes.data, x.ctypes.data, n, int(CAPS[-1]), out.ctypes.data)
        if out[size - 1, 0] + 2512 > CAPS[-1]:
            break
        n *= 2
    if check:
        a, r, o = unpack(w)
        u = np.zeros((size, 16))
        cost = np.full(size, 48 + 8 * 32)
        for t, z in enumerate(x[:size].T):
            u = np.maximum(0.0, u @ r.T + z[:, None] * a)
            if t > 0:
                cost += (u > 0).sum(1) * (10 if t == 9 else 16)
        hit = (u @ o.T).argmax(1) == np.argsort(x[:size], axis=1)[:, -2]
        np.testing.assert_array_equal(out[:size, 0], 2048 + cost.cumsum())
        np.testing.assert_array_equal(out[:size, 1], hit.cumsum())
    k = np.searchsorted(out[:size, 0], budget - 2512, side="right") + 1
    spent, hits = out[k - 1].transpose(2, 0, 1)
    assert (spent <= budget).all() and (spent + 2512 > budget).all()
    return np.stack((spent, hits, k))


def ordinary(w, counts, seed):
    n = int(counts.max() + 7) // 8 * 8
    x = np.random.default_rng(seed).standard_normal((10, n))
    _, d, _ = sample(w, n, x=x, trace=True)
    return (d[:, 0] == d[:, 1]).cumsum()[counts - 1]


def at_time(w, counts, seed):
    # Time calibration fixes sample sizes independently of any hits.
    s = np.random.default_rng(seed)
    return np.array(
        [
            [
                int(sample(w, int(n[j]), int(s.bit_generator.random_raw()), bits=bits))
                for j, bits in enumerate((64, 32))
            ]
            for n in counts
        ]
    )


def gap_truth(w, f, strata, seed):
    x, p, q = oriented(f)
    u = np.random.default_rng(seed)
    d = np.empty((2, len(x)), np.uint8)
    for i in range(0, len(x), 1440):
        h = slice(i, i + 1440)
        z = x[h]
        y = np.arange(len(z))
        a = ndtr(-z[y, p[h]])[:, None]
        b = ndtr(-z[y, q[h]])[:, None]
        xx = np.repeat(z[:, None, :], strata, axis=1)
        for half in (0, 1):
            v = np.cbrt((np.arange(strata) + u.random((len(z), strata))) / strata)
            xx[y, :, p[h]] = -ndtri(a * v * v)
            xx[y, :, q[h]] = -ndtri(b * v)
            inp = xx.reshape(-1, 10).T.copy()
            _, detailed, _ = sample(w, inp.shape[1], x=inp, trace=True)
            assert (detailed[:, 1].reshape(len(z), strata) == q[h, None]).all()
            d[half, h] = (detailed[:, 0].reshape(len(z), strata) == q[h, None]).sum(1)
    return d


def weights(f, c):
    n = c[3] + c[4]
    upper = f[:, 13].repeat(2) > 0
    w = np.where(upper, 1 / (6.0 * c[4]), 1 / (3.0 * c[3]))
    w[n * 2 :] = 0
    assert abs(w.sum() - 1.0) < 1.0e-12
    return w


def split_error(ray, q, weight, half):
    # Split products remove both reference noise terms.
    ref = q @ weight
    pred = ray @ weight
    gap = (pred - ref).prod()
    outer = (ref - half).prod()
    risk = (pred - half).prod()
    noise = (q.mean(0) - q.prod(0)) @ (weight**2)
    return np.array(
        [gap, outer, risk - gap - outer, risk, outer + noise, pred - ref.mean(), ref.mean() - half.mean()]
    )


def target_score(w, q, lock, b, s, j):
    flag, diag, pred = targeted(w)
    assert np.array_equal(diag, lock["detail"][b, s, j])
    for h, z in enumerate([flag, pred], 1):
        np.testing.assert_array_equal(digest(z), lock["hashes"][b, s, j, h])
    safe, last, lead, scaled, win2, win3, decision, gate = flag.T
    miss = 1 - q.mean(0)
    tri = np.stack((np.ones(len(q.T)), pred[0], pred[1]))
    mse = (tri - q[0]) * (tri - q[1])
    a = []
    for select in [safe, last, lead, scaled]:
        totals = [
            select.sum(),
            miss[select].sum(),
            miss[select & (~win2 | ~win3)].sum(),
            miss[select & decision].sum(),
            miss[select & gate].sum(),
            miss[select & ~gate].sum(),
        ]
        a.append(np.r_[totals, mse[:, select].sum(1)])
    return np.stack(a)


def observe(b):
    tic = process_time()
    w = models(b, N, ROOTSEED)
    with np.load(OUT / "forecast.npz") as z:
        c = z["counters"][b]
        y = z["y"][b, ..., 0]
    with np.load(OUT / "high.npz") as z:
        high = z["y"][b, :, :NH_DIAG, -1, 0]
    with np.load(OUT / "conditional.npz") as z:
        lock = dict(z.items())
    with np.load(OUT / "timing.npz") as z:
        pay = z["paid"][b]
    t = np.empty((2, N, 2), np.int32)
    iid = np.empty((2, N, 3, 4), np.int32)
    clock = np.empty((2, N, 4, 2), np.int32)
    sparse_iid = np.empty((2, N, SPARSE_REPS, 3, 2, 4), np.int32)
    f, _ = placements(3)
    h = placements(8)[0]
    cond = np.empty((2, NC, 2, 2 * len(f)), np.uint8)
    scores = np.empty((2, NC, len(CONDITIONAL), 2))
    risk = np.empty((2, NC, 7))
    targets = np.empty((2, NC, 4, 9))
    hitop = np.empty((2, NH_DIAG, 2, 2 * len(h)), np.uint8)
    hirisk = np.empty((2, NH_DIAG, 7))
    condpred = conditional(w[:, :NC].copy())
    for s, j in np.ndindex(2, N):
        model = w[s, j]

        def seed(k, j=j, s=s):
            return [ROOTSEED + k, b, j, s]

        t[s, j] = panel(model, REF, seed(100))
        half = t[s, j] / (REF // 2)
        work = np.stack((c[s, j, :, 0], CAPS))
        n = np.stack((work[0] // 2880, CAPS // 2880, (CAPS - 2048) // 2512))
        iid[s, j] = ordinary(model, n, seed(200))
        clock[s, j] = at_time(model, pay[s], seed(201))
        for k in range(SPARSE_REPS):
            sparse_iid[s, j, k] = sparse(model, work, [*seed(202), k], j == k == 0)
        if j < NC:
            rays = condpred[s, j]
            np.testing.assert_array_equal(digest(rays), lock["hashes"][b, s, j, 0])
            cond[s, j] = gap_truth(model, f, STRATA, seed(300))
            q = cond[s, j].astype(float) / STRATA
            v = weights(f, c[s, j, -1])
            assert abs(rays[0] @ v - y[s, j, -1]) < 1e-12
            scores[s, j, :, 0] = ((rays - q[0]) * (rays - q[1])) @ v
            scores[s, j, :, 1] = (rays - q.mean(0)) @ v
            risk[s, j] = split_error(rays[0], q, v, half)
            targets[s, j] = target_score(model, q, lock, b, s, j)
        if j < NH_DIAG:
            pred, ct, pr = high_rays(model)
            np.testing.assert_array_equal(digest(pr), lock["widehash"][b, s, j])
            assert pred == high[s, j]
            v = weights(h, ct)
            assert abs(pr @ v - pred) < 1e-12
            hitop[s, j] = gap_truth(model, h, HIGH_STRATA, seed(301))
            hirisk[s, j] = split_error(pr, hitop[s, j].astype(float) / HIGH_STRATA, v, half)
        if (j + 1) % 128 == 0 or j + 1 == N:
            print("Reference", b, s, j + 1, "CPU", round(process_time() - tic, 2), flush=True)
    clean = panel(bases()[b], CLEAN_REF, [ROOTSEED + 400, b])
    np.savez_compressed(
        OUT / f"truth{b}.npz",
        truth=t,
        iid=iid,
        clock=clock,
        sparse=sparse_iid,
        cond=cond,
        scores=scores,
        risk=risk,
        targets=targets,
        hitop=hitop,
        hirisk=hirisk,
        clean=clean,
    )


if __name__ == "__main__":
    for b in map(int, sys.argv[1:]):
        observe(b)
