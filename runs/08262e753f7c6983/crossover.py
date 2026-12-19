"""Exploratory checks after observing opposite n4 effects in the two widths."""

from itertools import combinations

import numpy as np
from learn import TIMES, WIDTHS, key
from measure import MAIN, logits, panel
from report import BOOT, DRAWS, Results, row

from az.field import unpack

PAIRS = tuple(combinations(range(1, 5), 2))


def switches(v, d, mirror):
    x, rank, edits = panel(4)
    w = unpack(v.astype(float), d, 4)
    z = np.stack([logits(w, q) for q in [x, edits["hi"][1], edits["lo"][1]]])
    winner = z.argmax(2)
    choices = z == z.max(2, keepdims=True)
    strict = (choices.sum(2) == 1).all(0)
    # A shared random tie priority picks the first element of the union.
    same = (choices[0] & choices[1:]).sum(2) / (choices[0] | choices[1:]).sum(2)
    j = (winner[0] != winner[1]).astype(int) - (winner[0] != winner[2])
    r = rank[np.arange(len(x)), winner]
    r = r + 1 if mirror else 4 - r
    counts = []
    for s in [1, 2]:
        low, high = np.minimum(r[0], r[s]), np.maximum(r[0], r[s])
        counts.append([((low == a) & (high == b)).mean() for a, b in PAIRS])
    split = np.subtract(*counts)
    assert split.sum() == j.mean()
    return j, strict, (same[1] - same[0]).mean(), split


def diagnose(directory):
    stats = Results(directory / f"metrics{MAIN}.npz")
    avg = stats.mean
    print("Exploratory after readout. n4 natural J at common peak rates, N-R switch by width.")
    for peak, a, b in [(".01", "L", "N"), (".02", "N", "L")]:
        small = stats.at(4, 4, a, 2048, "J")
        large = stats.at(16, 4, b, 2048, "J")
        row(f"{peak} t2048 d4 natural J", avg(small))
        row(f"{peak} t2048 d16 natural J", avg(large))
        row(f"{peak} t2048 d16-d4 natural J", avg(large - small))
    for t in [512, 1024, 2048, 4096]:
        diffs = []
        for d in WIDTHS:
            j = stats.at(d, 4, "N", t, "J") - stats.at(d, 4, "R", t, "J")
            row(f"t{t} d{d} N-R J", avg(j))
            diffs.append(j)
        row(f"t{t} d16-d4 N-R J", avg(diffs[1] - diffs[0]))
    print("Shared priority integrates ties. Joint strict keeps unique winners on all six evaluations.")
    print("J N-R by unordered chosen-rank pair. 1 highest. Reflect R ranks only during pulse.", PAIRS)
    with np.load(directory / "states.npz") as paths, np.load(directory / "repeat.npz") as alt:
        for d in WIDTHS:
            for t in (2048, 4096):
                j = TIMES.index(t)
                pairs = []
                for a in "NR":
                    v = paths[key(d, 4, a)]
                    cases = [switches(z, d, t == 2048 and a == "R") for z in v[:, j]]
                    data = [np.stack(q) for q in zip(*cases)]
                    np.testing.assert_array_equal(stats.at(d, 4, a, t, "J"), data[0].mean(1))
                    pairs.append(data)
                (u, m, p, c), (v, n, q, r) = pairs
                mask = m & n
                label = f"d{d} t{t}"
                row(label + " N-R J random tie priority", avg(p - q))
                row(label + " N-R J jointly strict", avg(((u - v) * mask).mean(1)) / avg(mask.mean(1)))
                row(label + " strict coverage", avg(mask.mean(1)))
                row(
                    label + " N-R current teacher accuracy",
                    avg(
                        stats.at(d, 4, "N", t, "acc") - stats.at(d, 4, "R", t, "own" if t == 2048 else "acc")
                    ),
                )
                print("  ", label, "pairs", *(f"{vv:.6f}" for vv in (c - r).mean(0)))
                if t == 2048:
                    f = stats.at(d, 4, "N", "F", "J") - stats.at(d, 4, "R", "F", "J")
                    row(label + " N-R forecast J", avg(f))
                if j < alt[key(d, 4, "N")].shape[1]:
                    a, b = [
                        np.array([switches(z, d, False)[0].mean() for z in alt[key(d, 4, a)][:, j]])
                        for a in "NR"
                    ]
                    ix = np.random.default_rng(BOOT).integers(len(a), size=(DRAWS, len(a)))
                    row(label + " N-R J alternate batches", np.r_[(a - b).mean(), (a - b)[ix].mean(1)])


def rates(directory, count):
    from learn import FIRST, rate, stock

    print("Exploratory after observing N-R at native peaks. Matched peak R t2048, first", count, "starts.")
    stats = Results(directory / f"metrics{MAIN}.npz")
    ix = np.random.default_rng(BOOT).integers(count, size=(DRAWS, count))
    avg = lambda x: np.r_[x.mean(), x[ix].mean(1)]
    delta = {}
    for d in WIDTHS:
        target = rate(d, "L")
        j = []
        for seed in range(FIRST, FIRST + count):
            v = stock(seed, d, 4, "R", 2048, peak=target)
            j.append(switches(v, d, False)[0].mean())
        delta[d, target] = stats.at(d, 4, "L", 2048, "J")[:count] - np.array(j)
        delta[d, rate(d, "N")] = (stats.at(d, 4, "N", 2048, "J") - stats.at(d, 4, "R", 2048, "J"))[:count]
        print("  d", d, "alternative R peak", target, "J", *(f"{v:.6f}" for v in j))
    for peak in (0.01, 0.02):
        for d in WIDTHS:
            row(f"{peak} d{d} N-R J", avg(delta[d, peak]))
        row(f"{peak} d16-d4 N-R J", avg(delta[16, peak] - delta[4, peak]), over=0)
