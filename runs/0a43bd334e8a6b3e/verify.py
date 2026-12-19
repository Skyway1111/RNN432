"""Reconstruct the intervals in NumPy from absolute intercepts and slopes."""

import sys
from time import process_time
import numpy as np
from scipy.special import ndtr

import area, center, data, flow, line, refine, rivals
from cohorts import LEVELS, weights, read
from reference import stream, HALF, ACTIVE, verify_class
from treatment import policy, conditional, direct, numpy_check


def scalar(w, t, treat=0):
    a, R, O = data.as_tuple(w)
    i, j, k = t[10:13].astype(int)
    u = t[k]
    h = t[17]
    cuts = [u, t[j], t[i], h]
    labels = [j, k, i]
    base = np.zeros(16)
    for x in t[:k]:
        base = np.maximum(R @ base + x * a, 0)
    pieces = [(u, h, R @ base, a)]
    if treat:
        ids, scales, _ = policy(w)
        q = ids[0]
        r, g = (q, 1.0) if treat == 1 else (ids[1 + int(k == 9)], scales[int(k == 9)])
        shift = R[q] @ base
        l = max(0, shift + a[q] * u)
        right = max(0, shift + a[q] * h)
        slope = (right - l) / (h - u)
        off = l - u * slope
    for stage in range(k, 10):
        nxt = []
        M = O if stage == 9 else R
        for lo, hi, b, d in pieces:
            roots = np.divide(-b, d, where=d != 0, out=np.full_like(d, np.inf))
            x = np.r_[lo, np.unique(roots[(roots > lo) & (roots < hi)]), hi]
            for L, H in zip(x[:-1], x[1:]):
                mask = b + d * 0.5 * (L + H) > 0
                B = b * mask
                D = d * mask
                if treat and stage == k:
                    B[r] += g * (off - B[q])
                    D[r] += g * (slope - D[q])
                nxt.append(
                    (L, H, M @ B + (t[stage + 1] * a if stage < 9 else 0), M @ D)
                )
        pieces = nxt
    mass = np.zeros(3)
    for lo, hi, b, d in pieces:
        for j, q in enumerate(labels):
            l = max(lo, cuts[j])
            r = min(hi, cuts[j + 1])
            if r <= l:
                continue
            for g in range(10):
                if g == q:
                    continue
                c, s = b[q] - b[g], d[q] - d[g]
                if s > 0:
                    l = max(l, -c / s)
                elif s < 0:
                    r = min(r, -c / s)
                elif c < 0 or (c == 0 and q > g):
                    r = l
            if r > l:
                mass[j] += ndtr(r) - ndtr(l)
    return mass / t[16]


def lines(quick=False):
    rng = np.random.default_rng(2437500)
    t, _ = center.layout(8)
    wc = weights(2)[:, :, 0]
    if quick:
        from explore import dev

        wc = dev(1)[:2, :, 0]
    comparisons = []
    controls = []
    for h in range(2 if quick else 48):
        b = rng.integers(len(wc))
        w = wc[b, h % wc.shape[1]]
        groups = [
            rng.choice(np.flatnonzero(t[:, 12] == k), size=2) for k in range(2, 10)
        ]
        x = t[np.concatenate(groups)]
        exact = area.solve(w, x, 9000000, 4, True, "wide")[1]
        f = center.compute(w, x, 9000000, True)[1]
        z = conditional(w, x)[1]
        for i, row in enumerate(x):
            raw = scalar(w, row)
            diffs = [
                max(abs(raw - exact[i, :3])),
                max(abs(raw - f[i, :3])),
                abs(raw.sum() - z[i, 0]),
            ]
            for kind in (1, 2):
                diffs.append(abs(scalar(w, row, kind).sum() - z[i, kind]))
            comparisons.append(diffs)
        trials = rng.standard_normal((2048, 10))
        codes, norm = numpy_check(w, trials)
        _, c = direct(w, trials, True)
        controls.append([np.sum(codes != c), norm])
    d = np.array(comparisons)
    print(
        "scalar lines wide, live, unmodified and two edits",
        len(d),
        "rms",
        np.mean(d * d, 0) ** 0.5,
        "max",
        d.max(0),
    )
    print(
        "direct edit mismatches and maximal norm error",
        np.sum(np.array(controls)[:, 0]),
        np.max(controls, 0)[1],
    )
    assert d[:, [0, 2, 3, 4]].max() < 1e-7 and np.sum(np.array(controls)[:, 0]) == 0


def models():
    rng = np.random.default_rng(2437510)
    for g in range(3):
        w = weights(g)
        data.setup_rank()
        for n in LEVELS:
            t, x = center.layout(n)
            cap = n * 900000
            source = read(f"f{g}_{n}")
            prev, work = source["pred"], source["work"]
            new = center.compute(w, t, cap, name="replay", blocks=x)[0]
            opt = center.compute(w, t, cap, name="release", blocks=x)[0]
            np.testing.assert_array_equal(new[..., :3], opt[..., :3])
            np.testing.assert_array_equal(prev[..., 0], new[..., 0])
            np.testing.assert_array_equal(work[..., 0, 0], new[..., 1])
            np.testing.assert_array_equal(work[..., 0, 3], len(t) - new[..., 2])
            parent = area.solve(w, area.geometry(n), cap, 0)[0]
            np.testing.assert_array_equal(parent[..., 0], prev[..., 1])
            sample = rng.choice(w.size // 432, 48, replace=False)
            gaps = []
            for row, p in zip(
                w.reshape(-1, 432)[sample], prev.reshape(-1, prev.shape[-1])[sample]
            ):
                triple = data.as_tuple(row)
                other = np.array(
                    [
                        fn.estimate(triple, cap)[0]
                        for fn in (center, area, flow, refine, line)
                    ]
                )
                gaps.append(abs(other - p[:5]))
            print(
                "replay",
                g,
                n,
                "all live/release/area exact. max public forecast difference",
                np.max(gaps, 0),
                flush=True,
            )
            assert np.max(gaps) < 1e-12


def gauge():
    rng = np.random.default_rng(2437520)
    w = np.concatenate([weights(2)[:, :, 0], weights(0)[:, :, 0]], 1).reshape(-1, 432)
    variants = []
    for a in w:
        p = rng.permutation(16)
        d = 2.0 ** rng.integers(-4, 5, 16)
        x, R, O = data.as_tuple(a)
        variants.append(
            [
                np.r_[x * d, (d[:, None] * R / d).ravel(), (O / d).ravel()],
                np.r_[x[p], R[p][:, p].ravel(), O[:, p].ravel()],
            ]
        )
    v = np.array(variants)
    for n in (1, 8):
        tab, _ = center.layout(n)
        full = np.concatenate([w[:, None], v], axis=1)
        z = center.compute(full, tab, n * 900000)[0]
        y = center.compute(full, tab)[0]
        for key, r in (("budget", z), ("all", y)):
            gap = abs(r[:, 1:, 0] - r[:, :1, 0])
            print(
                "gauge",
                n,
                key,
                "rms",
                np.mean(gap**2, 0) ** 0.5,
                "max",
                gap.max(0),
                "crossed row counts",
                np.sum(r[:, 1:, 2] != r[:, :1, 2], 0),
                "mean work delta",
                np.mean(r[:, 1:, 1] - r[:, :1, 1], 0),
            )
            if key == "all":
                assert np.max(gap) < 0.001


def repeat_references():
    rng = np.random.default_rng(2437530)
    for g in range(3):
        w = weights(g)
        ref = read(f"truth{g}")["halves"]
        checked = 0
        # Regenerate each 1024-wide Box-Muller packet. NumPy evaluates raw inputs.
        for b in (0, 76, 191):
            s = b % len(w[b])
            j = b % w.shape[2]
            half = int(b > 0)
            state = stream([2432000 + g, b, s, j, half])
            x = np.empty((32, 10, 1024))
            score = 0
            for step in range(HALF // (1024 * len(x))):
                for chunk in x:
                    rivals.gaussian(state.ctypes.data, chunk.ctypes.data, 1024)
                score += verify_class(
                    w[b, s, j], x.transpose(1, 0, 2).copy().reshape(10, -1)
                )
            assert score == ref[b, s, j, half]
            checked += 1
        newer = []
        for b in rng.choice(len(w), 24, replace=False):
            j = int(rng.integers(w.shape[2]))
            cur = []
            for s, a in enumerate(w[b, :, j]):
                x = np.random.default_rng([2437600, g, int(b), s, j]).standard_normal(
                    (10, 65536)
                )
                phat = verify_class(a, x) / 65536
                p = ref[b, s, j].sum() / (2 * HALF)
                cur.append([phat - p, p * (1 - p) * (1 / 65536 + 1 / (2 * HALF))])
            newer.append(cur)
        diff, v = np.array(newer).transpose(2, 1, 0)
        print(
            "reference",
            g,
            "exact NumPy halves",
            checked,
            "independent replay aggregate z",
            diff.sum(1) / np.sqrt(v.sum(1)),
            flush=True,
        )


def choose():
    with (
        np.load(center.HERE / "indices.npz") as x,
        np.load(center.TMP / "again.npz") as y,
    ):
        assert list(x) == list(y)
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
        print("layout replay", len(x.files), "grids equal")


def fair():
    # 97e7344 takes recurrent source columns contiguously, unlike the packed direct kernel.
    samples = data.native(
        data.TMP / "fair.so",
        "samples",
        (data.P, data.P, data.I, data.I, data.P),
        data.I,
    )
    trace = np.empty((ACTIVE, 2), "i")
    for g in range(3):
        w = weights(g)
        observed = read(f"paired{g}")["stops"]
        work = np.stack([read(f"f{g}_{n}")["work"] for n in LEVELS], 3)
        cap = np.broadcast_to(center.CAPS, work.shape[:-2])
        limits = np.stack(
            (
                work[..., 0, 2],
                cap,
                work[..., 1, 2],
                work[..., 3, 2],
                work[..., 4, 2],
                work[..., 9, 2],
                work[..., 2, 0],
            ),
            -1,
        )
        for b, s, j in np.ndindex(w.shape[:-1]):
            a, r, o = data.as_tuple(w[b, s, j])
            v = np.r_[a, r.T.ravel(), o.ravel()]
            x = (
                np.random.default_rng([2435500 + g, b, s, j])
                .standard_normal((10, ACTIVE))
                .T.copy()
            )
            budget = limits[b, s, j]
            n = samples(
                v.ctypes.data,
                x.ctypes.data,
                ACTIVE,
                int(budget.max()),
                trace.ctypes.data,
            )
            assert n < ACTIVE
            ix = np.searchsorted(trace[:n, 0], budget - 2512, side="right")
            assert ix.max() < n
            actual = np.stack((ix + 1, trace[ix, 1], trace[ix, 0]), -1)
            if not np.array_equal(actual, observed[b, s, j]):
                raise AssertionError((g, b, s, j, actual, observed[b, s, j]))
        print(
            "archived sparse replay",
            g,
            "all",
            limits.size,
            "draw counts, hits, work equal",
            flush=True,
        )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        start = process_time()
        dict(
            quick=lambda: lines(True),
            lines=lines,
            models=models,
            gauge=gauge,
            reference=repeat_references,
            fair=fair,
            choose=choose,
        )[arg]()
        print(arg, "CPU", round(process_time() - start, 3))
