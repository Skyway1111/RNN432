"""Independent iid crossing times for the two archived trajectories."""

from hashlib import sha256
from itertools import chain

import numpy as np

from scores import benchmarks, STEPS, controls, fit_two, forward, metrics, nets, scale, stat


def fmt(a):
    return " ".join(f"{x:.8f}" for x in a)


def panel(n, base, count):
    rng = np.random.default_rng(base + n)
    rng.standard_normal((1024 if base == 873000 else 2048, n))
    x = rng.standard_normal((count, n))
    return x, np.argpartition(x, -2, axis=1)[:, -2]


def passes(x):
    m, s = stat(x)
    return m > 4 * s


def compare(z, y, factor):
    loss, acc = metrics(z, y)
    cal, _ = metrics(z * factor, y)
    return np.array((loss, cal, acc))


def infer(values, controls, limits):
    loss, tuned, acc = values
    result = {name: [passes(k - loss), passes(k - tuned)] for name, k in limits[0].items()}
    result.update({name: [passes(acc - k)] for name, k in limits[1].items()})
    result.update(
        {name: [passes(L - loss), passes(L - tuned), passes(acc - A)] for name, (L, A) in controls.items()}
    )
    return result


def run(n, bound, count=131072, steps=STEPS):
    lo, up, cell = bound
    print("study n calibration test seeds count test", n, 873000 + n, 873100 + n, 873200 + n, count)
    xc, yc = panel(n, 873000, count // 2)
    test = [panel(n, j, count) for j in [873100, 873200]]
    exact = benchmarks(n)
    for k, v in exact.items():
        print("exact accuracy", k, v, float(v))
    old = 0.917285729100 if n == 3 else 1.282124604611
    limits = ({"old": old, "new": (lo * 10**12 // 1) / 10**12}, {k: float(a) for k, a in exact.items()})
    bases = [{}, {}]
    test_features = [controls(x, cell) for x, _ in test]
    print("control inverse_temp_or_coefficients | rawCE SE calibratedCE SE acc SE | repeat | tied-max fractions")
    for name, z in controls(xc, cell).items():
        double = isinstance(z, tuple)
        factor = fit_two(z, yc) if double else [scale(z, yc)]
        rows, ties = [], []
        for (_, y), features, bench in zip(test, test_features, bases):
            w = features.pop(name)
            v = w[0] * factor[0] + w[1] * factor[1] if double else w
            packed = compare(v, y, 1.0 if double else factor[0])
            ties.append(((v == v.max(1, keepdims=True)).sum(1) > 1).mean())
            bench[name] = packed[1:]
            rows.extend(map(stat, packed))
        print(name, fmt(factor), "|", fmt(np.ravel(rows)), "|", fmt(ties))
    del test_features
    ws = nets(n, steps)
    digest = sha256(b"".join(a.tobytes() for a in chain.from_iterable(ws.values()))).hexdigest()
    print("weights SHA256 (s,t then Wi,Wh,Wo FP64)", digest)
    print("s updates invT rawCE SE calCE SE acc SE then repeat")
    hits, gaps = {}, {}
    for (seed, t), w in ws.items():
        factor = scale(forward(xc, w), yc)
        values = [compare(forward(x, w), y, factor) for x, y in test]
        print(seed, t, fmt([factor] + [a for p in values for k in p for a in stat(k)]))
        scores = [infer(v, b, limits) for v, b in zip(values, bases)]
        for key, left in scores[0].items():
            row = hits.setdefault((seed, key), ["-"] * len(left))
            for j, (a, b) in enumerate(zip(left, scores[1][key])):
                if a and b and row[j] == "-":
                    row[j] = str(t)
        if t in (1024, 2048, 4096, 8192):
            gaps[seed, t] = [
                a
                for v, b in zip(values, bases)
                for diff in (b["homog"][0] - v[0], b["dual"][0] - v[0], v[2] - b["asym"][1], v[2] - b["tilt"][1])
                for a in stat(diff)
            ]
    print(
        "first passing both at 4SE by s=0..4. old/new raw/tuned CE. scalar/group/powers/all_additive acc. empirical controls paired raw/tuned/acc"
    )
    for key in [key for seed, key in hits if seed == 0]:
        print("first", n, key, *("/".join(hits[s, key]) for s in range(5)))
    print("s updates paired gains vs homog CE, dual CE, asym Acc, tilt Acc with SE then repeat")
    for key, row in gaps.items():
        print(*key, fmt(row))
    return hits
