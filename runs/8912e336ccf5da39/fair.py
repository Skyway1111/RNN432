"""Compare against iid with inactive columns skipped and bracket warm wall cost."""

import ctypes as ct
import sys
from time import perf_counter

import gap
import numpy as np
import report
from audit import direct
from experiment import OUT
from reference import REF, ROOT, SIGMAS, classify, weights

DEV = "smoke" in sys.argv
DST = ROOT / ".cache/smoke" if DEV else OUT
ROOT_SEED = 2073000 if DEV else 2063000
CAP = np.array(gap.BUDGETS)
MAX = 2512
sample = ct.CDLL(str(ROOT / ".cache/fair.so")).samples
sample.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
sample.restype = ct.c_int


def sparse(w, budget, seed, check):
    n = 4608
    v = gap.pack(w)
    while True:
        x = np.random.default_rng(seed).standard_normal((n, 10))
        out = np.empty((n, 2), np.int32)
        rows = sample(v.ctypes.data, x.ctypes.data, n, int(CAP[-1]), out.ctypes.data)
        trace = out[:rows]
        if rows < n or trace[-1, 0] + MAX > CAP[-1]:
            break
        n *= 2
    if check:
        logits, z = direct(w, x[:rows])
        active = (z > 0).sum(-1)
        cost = 48 + 8 * 32 + 16 * active[:, 1:-1].sum(-1) + 10 * active[:, -1]
        hit = logits.argmax(1) == x[:rows].argsort(1)[:, -2]
        np.testing.assert_array_equal(trace[:, 0], 2048 + cost.cumsum())
        np.testing.assert_array_equal(trace[:, 1], hit.cumsum())
    k = 1 + np.searchsorted(trace[:, 0], budget - MAX, side="right")
    spent, hits = trace[k - 1].transpose(2, 0, 1)
    assert (spent <= budget).all() and (spent + MAX > budget).all()
    return np.stack([spent, hits, k]), n


def evaluate():
    src, data = report.load()
    ops = src["ops"][..., 0]
    time0 = perf_counter()
    panels = np.empty((*ops.shape[:3], 3, 2, 4), np.int32)
    max_len = 0
    for b, s, j in np.ndindex(*ops.shape[:3]):
        budget = np.stack([ops[b, s, j], CAP])
        t, n = sparse(weights(b, j, s, DEV), budget, [ROOT_SEED + 200, b, j, s], j == 0)
        panels[b, s, j] = t
        max_len = max(n, max_len)
    print(
        "Sparse iid replayed. Verified first draws of each group against dense NumPy, maximum stream allocation",
        max_len,
        "wall",
        round(perf_counter() - time0, 3),
    )
    np.savez_compressed(DST / "sparse.npz", panels=panels)
    p = data["truth"].sum(-1) / REF
    corr = p[..., None, None] * (1 - p[..., None, None]) / (REF - 1)
    spend, hits, k = np.moveaxis(panels, 3, 0)
    iid = (hits / k - p[..., None, None]) ** 2 - corr
    y = src["y"][..., 0]
    ms = (y - p[..., None]) ** 2 - corr[..., 0, :]
    z = report.resample(np.concatenate([ms[..., None, :], iid], axis=3))
    ci = report.band(z[..., 0:1, :] / z[..., 1:, :])
    print(
        "Gap MSE / realized sparse iid MSE at primary per-model spend then at full cap, paired pointwise 95%"
    )
    for s, sigma in enumerate(SIGMAS):
        print("Mean samples at primary spend then full cap", sigma, np.round(k[:, s].mean((0, 1)), 2))
        print(
            "Mean operations at primary spend then full cap", sigma, np.round(spend[:, s].mean((0, 1)), 1)
        )
        for g, name in enumerate(report.GROUPS):
            print(sigma, name, *map(report.fmt, ci[:, g, s].reshape(3, -1).T))
    return ms, p


def wall(ms, p):
    rng = np.random.default_rng(ROOT_SEED + 400)
    ws = [weights(b, j, s, DEV) for j, b, s in np.ndindex(1 if DEV else 8, 6, 2)]
    rates = np.arange(1.0, 3.1, 0.5)
    all_times = []
    print(
        "Randomized interleaved wall blocks. Median [25%,75%] us per model, gap, plain, iid at five sizes."
    )
    for b, B in enumerate(gap.BUDGETS):
        f, r = gap.geometry(gap.multiplicity(B))
        ns = np.rint((B // 2880) * rates / 8).astype(int) * 8
        funcs = [lambda w: gap.estimate(w, B), lambda w: gap.predict(gap.pack(w), f, r, B, gap.NO_SPLIT)]
        funcs.extend(lambda w, n=n: classify(w, rng.standard_normal((10, n))) / n for n in ns)
        for fn in funcs:
            fn(ws[0])
        times = np.empty((1 if DEV else 9, len(funcs)))
        for t in range(len(times)):
            for index in rng.permutation(len(funcs)):
                fn = funcs[index]
                start = perf_counter()
                for w in ws:
                    fn(w)
                times[t, index] = 1.0e6 * (perf_counter() - start) / len(ws)
        all_times.append(times)
        med = np.median(times, 0)
        print(
            B,
            "iid rows",
            *ns,
            "median",
            *med.round(2),
            "quartiles",
            np.percentile(times, [25, 75], axis=0).round(2),
        )
        for s, sigma in enumerate(SIGMAS):
            v = (p[:, s] * (1 - p[:, s])).mean() * REF / (REF - 1)
            print(
                sigma, "gap risk / true iid at listed sizes", *np.round(ms[:, s, :, b].mean() * ns / v, 4)
            )
    np.savetxt(
        DST / "timings.tsv",
        np.column_stack([np.repeat(CAP, len(times)), np.concatenate(all_times)]),
        fmt="%.6f",
        delimiter="\t",
        header="B gap plain iid1 iid1.5 iid2 iid2.5 iid3",
    )


if __name__ == "__main__":
    wall(*evaluate())
