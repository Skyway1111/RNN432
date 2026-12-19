"""Exploratory limits of the fixed rule. Independent of primary scoring."""

import sys
import time
from functools import cache

import gap
import numpy as np
import report
from experiment import OUT
from reference import DATA, NAMES, ROOT, SIGMAS, base, panel

PANEL = (0, 22, 24, 25, 27, 29, 30)
LARGE = (14_400_000, 28_800_000, 57_600_000, 100_000_000)
SMOKE = "smoke" in sys.argv
START = 2073000 if SMOKE else 2063000
DST = ROOT / ".cache/smoke" if SMOKE else OUT
METHODS = ("gap", "plain", "lattice")


def spec(a):
    return (
        6 if a == 0 else 5,
        1 if SMOKE else 96 if a == 0 else 24,
        LARGE if a == 0 else gap.BUDGETS,
        8192 if SMOKE else 2 ** (19 if a else 20),
    )


@cache
def checkpoint(a, b):
    if not a:
        return base(b)
    with np.load(DATA.parent / "checkpoints.npz") as data:
        return tuple(data[f"s{b}.{2**a}.{name}"] for name in ("Wi", "Wh", "Wo"))


def cohort(a, b, s):
    rng = np.random.default_rng(START + (100 if a else 0) + b)
    w = checkpoint(a, b)
    for j in range(spec(a)[1]):
        yield j, tuple(x + SIGMAS[s] * rng.standard_normal(x.shape) for x in w)


def forecasts():
    import torch

    from az.estimators import lattice
    from az.model import W

    torch.set_num_threads(1)
    assert lattice.DEV == "cpu"
    arrays = {}
    t0 = time.process_time()
    for a in PANEL:
        bases, n, caps, _ = spec(a)
        y = np.empty((bases, 2, n, 4, 3))
        cost = np.empty_like(y, dtype=np.int32)
        cut = np.zeros((*y.shape[:-1], 2), np.int32)
        for b, s in np.ndindex(bases, 2):
            if a == 30:
                for z, x in zip(checkpoint(a, b), base(b + 1)):
                    np.testing.assert_array_equal(z, x)
            for j, w in cohort(a, b, s):
                v = gap.pack(w)
                for k, B in enumerate(caps):
                    ix = b, s, j, k
                    f, r = gap.geometry(gap.multiplicity(B))
                    for method in (0, 1):
                        est, c, _ = gap.predict(v, f, r, B, method)
                        y[(*ix, method)] = est
                        cost[(*ix, method)] = c[0]
                        cut[(*ix, method)] = c[3] + c[4]
                        if method == 0 and j == 0:
                            assert (est, c[0]) == gap.estimate(w, B)
                    y[(*ix, 2)], cost[(*ix, 2)] = lattice.estimate(W(*w), B)
            if not a:
                print("large budget forecast", b, s, round(time.process_time() - t0, 2), flush=True)
        assert np.all((0 <= y) & (y <= 1)) and (cost > 0).all()
        assert np.all(cost <= np.asarray(caps)[:, None])
        arrays.update({f"y{a}": y, f"ops{a}": cost, f"cut{a}": cut})
        print(
            "forecast panel",
            a,
            "models",
            n * bases * 2,
            "total CPU",
            round(time.process_time() - t0, 2),
            flush=True,
        )
    np.savez_compressed(DST / "limits.npz", **arrays)


def references(s):
    arrays = {}
    t0 = time.process_time()
    for a in PANEL:
        bases, n, _, nref = spec(a)
        hits = np.empty((bases, n, 2), np.int32)
        for b in range(bases):
            for j, w in cohort(a, b, s):
                hits[b, j] = panel(w, [START + 500, a, b, j, s], nref)
        print(
            "reference",
            s,
            "panel",
            a,
            "models",
            n * bases,
            "CPU",
            round(time.process_time() - t0, 2),
            flush=True,
        )
        arrays[f"counts{a}"] = hits
    np.savez_compressed(DST / f"limitref{s}.npz", **arrays)


def score():
    z = np.load(DST / "limits.npz")
    obs = [np.load(DST / f"limitref{s}.npz") for s in range(2)]
    print(
        "Exploratory limits. a=0 denotes six final models with larger caps, others denote 5 zoo seeds and training power a"
    )
    print("sigma a copy_count p then full ratios and CIs for gap, plain, lattice. No proposed overruns.")
    rows = []
    for a in PANEL:
        bases, n, caps, nref = spec(a)
        report.RNG = np.random.default_rng(START + 600)
        hits = np.stack([o[f"counts{a}"] for o in obs], 1)
        y = z[f"y{a}"]
        cost = z[f"ops{a}"]
        cut = z[f"cut{a}"]
        p = hits.sum(-1) / nref
        v = p[..., None, None] * (1 - p[..., None, None]) * nref / (nref - 1)
        risk = (y - p[..., None, None]) ** 2 - v / nref
        b0 = v / (np.array(caps)[:, None] // 2880)
        b1 = v / (cost // 2880)
        boot = report.resample(np.stack(np.broadcast_arrays(risk, b0, b1), axis=-1))
        full = report.band(boot[..., 0] / boot[..., 1])
        actual = report.band(boot[..., 0] / boot[..., 2])
        for s, sigma in enumerate(SIGMAS):
            print(
                sigma,
                a,
                bases * n,
                round(p[:, s].mean(), 5),
                *[" ".join(report.fmt(ci) for ci in full[:, -1, s, :4, i].T) for i in range(3)],
            )
            for b in [*range(bases), -1]:
                sl = slice(None) if b < 0 else slice(b, b + 1)
                name = "all" if b < 0 else NAMES[b] if not a else f"s{b}"
                for i, method in enumerate(METHODS):
                    for k, B in enumerate(caps):
                        x = cost[sl, s, :, k, i]
                        stopped = (cut[sl, s, :, k, i] > 0).sum() if i < 2 else 0
                        d = y[sl, s, :, k, i] - p[sl, s]
                        rows.append(
                            [
                                sigma,
                                a,
                                name,
                                method,
                                B,
                                x.size,
                                p[sl, s].mean(),
                                d.mean(),
                                risk[sl, s, :, k, i].mean(),
                                x.mean(),
                                x.min(),
                                x.max(),
                                (x > B).sum(),
                                stopped,
                                *actual[:, b, s, k, i],
                                *full[:, b, s, k, i],
                            ]
                        )
        if not SMOKE:
            for s in range(2):
                _, w = next(cohort(a, 0, s))
                repeat = panel(w, [START + 500, a, 0, 0, s], nref)
                np.testing.assert_array_equal(hits[0, s, 0], repeat)
                for k, B in enumerate(caps):
                    assert gap.estimate(w, B) == (y[0, s, 0, k, 0], cost[0, s, 0, k, 0])
    cols = "sigma power base method B n p bias mse mean_ops min_ops max_ops overruns cutoff_models actual lo_a hi_a full lo_f hi_f".split()
    report.tab("limits.tsv", cols, rows)
    print("Replayed a full reference and four primary forecasts per scale and panel")


if __name__ == "__main__":
    DST.mkdir(exist_ok=True, parents=True)
    if SMOKE or "forecast" in sys.argv:
        forecasts()
    if SMOKE or "reference" in sys.argv:
        for s in (0, 1) if SMOKE else [int(sys.argv[-1])]:
            references(s)
    if SMOKE or "score" in sys.argv:
        score()
