"""Alternative prices for zero padding and diagonal dot-product reductions."""

import subprocess
import sys
from time import perf_counter_ns
import numpy as np
import center
from cohorts import LEVELS, weights, save, read
from center import HERE, TMP


def build():
    source = (HERE / "hinges.cc").read_text()
    # Auxiliary counters only. The guard still uses the original work definition.
    for old, new in [
        ("struct Work {", "struct Work { int pad=0;"),
        ("active += n;", "active += n; pad+=48+16*(16-N);"),
        (
            "cost.used += N * __builtin_popcount(off);",
            "cost.used += N * __builtin_popcount(off); cost.pad+=(16-N)*__builtin_popcount(off);",
        ),
        (
            "cost.extra += N * (16 - __builtin_popcount(open));",
            "cost.extra += N * (16 - __builtin_popcount(open)); cost.pad+=48+16*(16-N);",
        ),
        ("cost.roots += n;", "cost.roots += n; if(!input)cost.pad+=n*(16-N);"),
        (
            "cost.used += N;",
            "cost.used += N; cost.pad+=(16-N)*(1+__builtin_popcount(no));",
        ),
        ("cost.used += 11;", "cost.used += 11; cost.pad+=6;"),
        ("cost.used += 10;", "cost.used += 10; cost.pad+=6;"),
        ("double(cost.saved),", "double(cost.pad),"),
    ]:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    (TMP / "pad.cc").write_text(source)
    # Counterfactual cap sensitivity, same answers whenever the full integral fits.
    for old, new in [
        ("return used + extra;", "return used + extra + pad;"),
        ("reserve(96 + 288 * (k - 2)", "reserve(96 + 336 * (k - 2)"),
        ("reserve(16 + 32 * N,", "reserve(624,"),
        ("reserve(33 + n * (N + 5)", "reserve(33 + n * 21"),
        ("reserve(32 + 16 * N +", "reserve(336 +"),
        ("reserve((k - first) * 288,", "reserve((k - first) * 336,"),
        ("reserve(150 * (out.n + 3)", "reserve(162 * (out.n + 3)"),
    ]:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    (TMP / "strict.cc").write_text(source)
    flags = "-O3 -march=native -std=c++17 -mprefer-vector-width=512 -ffp-contract=fast -fno-math-errno -shared -fPIC".split()
    for key, file in [
        ("pad", TMP / "pad.cc"),
        ("strict", TMP / "strict.cc"),
        ("replay", HERE / "hinges.cc"),
    ]:
        subprocess.run(["g++", *flags, file, "-o", TMP / (key + ".so")], check=True)


def strict(g):
    w = weights(g)
    fee = read(f"pad{g}")["fee"]
    results = []
    for k, n in enumerate(LEVELS):
        tab, p = center.layout(n)
        y = center.compute(w, tab, n * 900000, name="strict", blocks=p)[0]
        orig = read(f"f{g}_{n}")
        full = y[..., 2] == len(tab)
        np.testing.assert_array_equal(y[..., 0][full], orig["pred"][..., 0][full])
        np.testing.assert_array_equal(
            y[..., 1][full], (orig["work"][..., 0, 0] + fee[..., k])[full]
        )
        results.append(y[..., :3])
    save(f"strict{g}", z=np.stack(results, 3))


def compute(g):
    import flow

    w = weights(g)
    work = []
    missing = []
    for n in LEVELS:
        tab, p = center.layout(n)
        y = center.compute(w, tab, n * 900000, name="pad", blocks=p)[0]
        orig = read(f"f{g}_{n}")
        np.testing.assert_array_equal(y[..., 1], orig["work"][..., 0, 0])
        np.testing.assert_array_equal(y[..., 0], orig["pred"][..., 0])
        geom, r = flow.geometry(flow.multiplicity(n * 900000))
        forecast, c, _ = flow.eval_set(w, geom, r, n * 900000)
        np.testing.assert_array_equal(forecast, orig["pred"][..., 2])
        missing.append(len(geom) - c[..., 3] - c[..., 4])
        work.append(y[..., 8].astype("i"))
        print(
            g,
            n,
            "additional relative cost",
            np.mean(y[..., 8] / y[..., 1]),
            "exceed",
            np.sum(y[..., 8] + y[..., 1] > n * 900000),
            flush=True,
        )
    save(f"pad{g}", fee=np.stack(work, -1), flow_missing=np.stack(missing, -1))


def denormalized(n):
    rows = 146 * n
    raw = (TMP / f"table{n}").read_bytes()
    t = np.frombuffer(raw, np.float64, rows * 22).reshape(rows, 22)
    x = np.frombuffer(raw, np.float32, offset=t.nbytes).reshape(-1, 162)
    return t, x


def setup():
    w = weights(2)[:, 0, 0]
    rng = np.random.default_rng(2431450)
    times = np.empty((4, len(w), 2))
    sizes = []
    for idx, n in enumerate(LEVELS):
        t, x = center.layout(n)
        (TMP / f"table{n}").write_bytes(t.tobytes() + x.tobytes())
        sizes.append(t.nbytes + x.nbytes)
        for clone, orig in zip(denormalized(n), (t, x)):
            np.testing.assert_array_equal(clone, orig)
        for j in rng.permutation(len(w)):
            start = perf_counter_ns()
            tab, p = denormalized(n)
            fetched = perf_counter_ns()
            z, _, _ = center.compute(w[j], tab, n * 900000, blocks=p)
            done = perf_counter_ns()
            times[idx, j] = (fetched - start, done - start)
    print(
        "preexpanded bytes",
        sizes,
        "median us read and first answer",
        np.median(times, 1) * 0.001,
    )
    save("expanded", size=np.array(sizes), ns=times)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "build":
            build()
        elif a == "setup":
            setup()
        elif a == "strict":
            for g in range(3):
                strict(g)
        else:
            compute(int(a))
