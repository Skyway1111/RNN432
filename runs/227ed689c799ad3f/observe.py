"""Split held references and independent sampling controls after locking forecasts."""

import sys
from time import process_time

import numpy as np
from study import NH, OFFSET, REF, REPS, N, read, save, weights

import data
from data import CAPS, I, P

SPARSE = data.native(data.TMP / "fair.so", "samples", (P, P, I, I, P), I)
COUNT = CAPS // 2880
BATCH = 16


def chunk(ws, b, s, j, extra):
    block = BATCH
    reps = 3 if extra else 1
    stride = 8 if extra else 64
    root = OFFSET + (3000 if extra else 1000)
    seed = root + 2 * ((2 * b + s) * stride + j // block)
    v = ws[s, j : j + block]
    return np.stack([data.draws(v, REF * reps // 2, seed + t) for t in range(2)], -1)


def reference(ws, b, extra):
    n = ws.shape[1]
    ans = np.empty((2, n, 2), np.int32)
    start = process_time()
    for s in range(2):
        for j in range(0, n, BATCH):
            ans[s, j : j + BATCH] = chunk(ws, b, s, j, extra)
            if (j // BATCH + 1) % 16 == 0 or j + BATCH >= n:
                print(
                    "reference",
                    b,
                    s,
                    "extra",
                    extra,
                    "through",
                    min(j + BATCH, n),
                    "cpu",
                    round(process_time() - start, 2),
                    flush=True,
                )
    assert ((0 <= ans) & (ans <= REF * (3 if extra else 1) // 2)).all()
    return ans


def truth(b):
    ws = weights(b)
    assert read(f"pred{b}")["weights"][0] == data.digest(ws)
    assert read(f"high{b}")["weights"][0] == data.digest(ws[:, :NH])
    main = reference(ws, b, False)
    extra = reference(ws[:, :NH], b, True)
    save(f"ref{b}", main=main, extra=extra)


def ordinary(w, seed):
    n = int((COUNT[-1] + 7) // 8 * 8)
    x = np.random.default_rng(seed).standard_normal((10, n))
    z = np.empty((1, n, 2), np.int32)
    data.draws(w, n, 0, x=x, trace=z)
    return (z[0, :, 0] == z[0, :, 1]).cumsum()[COUNT - 1]


def sparse(w, seed, check=False):
    a, r, o = data.as_tuple(w)
    flat = np.r_[a, r.T.ravel(), o.ravel()]
    n = 6144
    while True:
        x = np.random.default_rng(seed).standard_normal((n, 10))
        out = np.empty((n, 2), np.int32)
        m = SPARSE(flat.ctypes.data, x.ctypes.data, n, int(CAPS[-1]), out.ctypes.data)
        if out[m - 1, 0] + 2512 > CAPS[-1]:
            break
        n *= 2
    if check:
        z = np.zeros((m, 16))
        cost = np.full(m, 48 + 8 * 32)
        for t, u in enumerate(x[:m].T):
            z = np.maximum(0, z @ r.T + u[:, None] * a)
            if t > 0:
                cost += (z > 0).sum(1) * (10 if t == 9 else 16)
        hit = (z @ o.T).argmax(1) == np.argsort(x[:m])[:, -2]
        np.testing.assert_array_equal(out[:m, 0], 2048 + cost.cumsum())
        np.testing.assert_array_equal(out[:m, 1], hit.cumsum())
    k = np.searchsorted(out[:m, 0], CAPS - 2512, side="right") + 1
    paid, hits = out[k - 1].T
    assert ((paid <= CAPS) & (paid + 2512 > CAPS)).all()
    return np.stack([paid, hits, k], -1)


def controls(b):
    ws = weights(b)
    q = np.empty((2, N, 4), np.int32)
    costs = read(f"time{b}")["paid"]
    hit = np.empty((2, N, 4, 2), np.int32)
    cheap = np.empty((2, N, 4, REPS, 3), np.int32)
    t = process_time()
    for s, z in enumerate(ws):
        for i, w in enumerate(z):
            q[s, i] = ordinary(w, [OFFSET + 200, b, s, i])
            for j in range(REPS):
                cheap[s, i, :, j] = sparse(w, [OFFSET + 201, b, s, i, j], i == j == 0)
        for g, v in enumerate(costs[s]):
            for j, bits in enumerate((64, 32)):
                seed = OFFSET + 300 + ((2 * b + s) * 4 + g) * 2 + j
                hit[s, :, g, j] = data.draws(z, int(v[j]), seed, bits)
        print("samples", b, s, "cpu", round(process_time() - t, 2), flush=True)
    assert ((0 <= hit) & (hit <= costs[:, None])).all() and ((0 <= q) & (q <= COUNT)).all()
    save(f"controls{b}", nominal=q, sparse=cheap, timed=hit, paid=costs)


if __name__ == "__main__":
    for b in map(int, sys.argv[2:]):
        if sys.argv[1] in ("controls", "both"):
            controls(b)
        if sys.argv[1] in ("truth", "both"):
            truth(b)
