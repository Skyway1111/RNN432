"""Exploratory decomposition on frozen rays and the same two sets of held strata."""

import sys
from time import process_time

import flow
import numpy as np
from observe import weights
from panels import (
    CAPS,
    HI,
    HIGH_STRATA,
    NAMES,
    NC,
    NH_DIAG,
    OUT,
    ROOTSEED,
    SCALE,
    STRATA,
    I,
    cohort,
    digest,
    ptr,
    sample,
)
from predict import conditional, high_rays, oriented, placements
from scipy.special import ndtr, ndtri
from score import archive, band, fmt, noise, pool, resample, table

STOPS = ("anchor", "first_win", "second_win", "watch_win", "third_win", "third_loss")
TRACE = flow.native("endpoints").endpoints
TRACE.argtypes = [ptr, ptr, I, ptr]
TRACE.restype = None


def stops(w, f, r, c, p, q):
    out = np.empty((len(p), 4, 3), "f4")
    TRACE(w.ctypes.data, f.ctypes.data, len(f), out.ctypes.data)
    win, lead, spread = np.moveaxis(out, 2, 0)
    win = win.astype(bool)
    side = f[:, 13].repeat(2).astype(int)
    threshold = r[side, 8] * np.where((side == 0) & (p < q), 0.5, 1).astype("f4")
    check = win[:, 0] & ((lead[:, 0] <= threshold * spread[:, 0]) | (p == 9))
    follow = ~win[:, 0] & win[:, 1] & (lead[:, 1] <= np.float32(0.01) * spread[:, 1])
    second = check | follow | (~win[:, 0] & ~win[:, 1])
    third = second & ~win[:, 2]
    count = 2 * (c[3] + c[4])
    use = np.column_stack((win[:, 0], check, ~win[:, 0], second, third, follow))
    np.testing.assert_array_equal(use[:count].sum(0), c[[1, 2, 5, 6, 7, 9]])
    name = np.select([third & ~win[:, 3], third, second & check, second, ~win[:, 0]], [5, 4, 3, 2, 1], 0)
    terminal = np.array([0, 1, 2, 2, 3, 3])[name]
    return side * len(STOPS) + name, name != 5, r[side, 4 + terminal]


def late_error(w, x, p, q, strata, seed, hits, accept, survival):
    # A terminal win predicts every later D succeeds, a terminal loss predicts none.
    rng = np.random.default_rng(seed)
    after = np.empty_like(hits, dtype=float)
    for start in range(0, len(p), 1440):
        h = slice(start, start + 1440)
        z = x[h]
        a = np.arange(len(z))
        u = ndtr(-z[a, p[h]])[:, None]
        v = ndtr(-z[a, q[h]])[:, None]
        inp = np.repeat(z[:, None, :], strata, axis=1)
        for split in range(2):
            level = (rng.random((len(z), strata)) + np.arange(strata)) / strata
            t = np.cbrt(level)
            inp[a, :, p[h]] = -ndtri(u * t * t)
            inp[a, :, q[h]] = -ndtri(v * t)
            _, detail, _ = sample(w, len(z) * strata, x=inp.reshape(-1, 10).T.copy(), trace=True)
            ok = detail[:, 0].reshape(len(z), strata) == q[h, None]
            np.testing.assert_array_equal(ok.sum(1), hits[split, h])
            later = level < survival[h, None]
            diff = accept[h, None].astype(float) - ok
            after[split, h] = (diff * later).mean(1)
    return after


def attribute(w, f, rule, position, c, ray, hits, strata, seed, gap_mse):
    x, p, q = position
    wt = weights(f, c)
    idx, accept, survival = stops(w, f, rule, c, p, q)
    after = late_error(w, x, p, q, strata, seed, hits, accept, survival)
    err = ray.astype(float)[None, :] - hits.astype(float) / strata
    total = err @ wt
    np.testing.assert_allclose(total.prod(), gap_mse, rtol=0, atol=2e-14)
    values = [wt]
    for part in (err - after, after):
        values += [wt * part.mean(0), wt * (part * total[::-1, None]).mean(0)]
    raw = np.stack([np.bincount(idx, z, minlength=2 * len(STOPS)) for z in values], axis=1)
    assert abs(raw[:, [2, 4]].sum() - gap_mse) < 2e-14
    return raw.reshape(2, len(STOPS), 5)


def measure():
    start = process_time()
    w = cohort(n=NC)
    locked = archive("conditional")
    for name, key, count, cap, k, strata, reseed in [
        ("forecast", "cond", NC, CAPS[-1], 3, STRATA, 300),
        ("high", "hitop", NH_DIAG, HI[-1], 8, HIGH_STRATA, 301),
    ]:
        data = archive(name)
        f, rule = placements(k)
        pos = oriented(f)
        out = np.empty((6, 2, count, 2, len(STOPS), 5))
        den = np.empty((6, 2, count))
        for b in range(6):
            refs = archive(f"truth{b}")
            obs = refs[key]
            den[b] = noise(refs["truth"][:, :count])[1] / (cap // 2880)
            high = name == "high"
            if not high:
                scores = conditional(w[b])
            for s, j in np.ndindex(2, count):
                model = w[b, s, j]
                c = data["counters"][b, s, j, -1]
                if high:
                    _, cc, ray = high_rays(model)
                    np.testing.assert_array_equal(c, cc)
                    np.testing.assert_array_equal(digest(ray), locked["widehash"][b, s, j])
                else:
                    ray = scores[s, j, 0]
                    np.testing.assert_array_equal(digest(scores[s, j]), locked["hashes"][b, s, j, 0])
                risk = refs["hirisk" if high else "risk"][s, j, 0]
                out[b, s, j] = attribute(
                    model, f, rule, pos, c, ray, obs[s, j], strata, [ROOTSEED + reseed, b, j, s], risk
                )
            print(
                "Replayed",
                cap,
                NAMES[b],
                count * 2,
                "models CPU",
                round(process_time() - start, 2),
                flush=True,
            )
        np.savez_compressed(OUT / f"parts_{key}.npz", out=out, den=den)


def report():
    rows = []
    for key, cap in [("cond", CAPS[-1]), ("hitop", HI[-1])]:
        z = archive("parts_" + key)
        x, den = z["out"], z["den"]
        raw = x.sum(axis=(3, 4))
        samples = pool(resample(np.concatenate((raw, den[..., None]), axis=-1)))
        pct = band(samples[..., [2, 4]] / samples[..., 5:])
        means = pool(x.mean(2)[None])[0]
        norm = pool(den.mean(2)[None])[0]
        print(
            "Exploratory split",
            cap,
            "mean error before/after final checked knot and contributions to gap MSE / full iid",
        )
        for b, base in enumerate((*NAMES, "all")):
            for s, sigma in enumerate(SCALE):
                total = means[b, s].sum((0, 1))
                print(base, sigma, total[[1, 3]].round(7), *map(fmt, pct[:, b, s].T))
                for h, side in enumerate(("lower", "upper")):
                    for i, stop in enumerate(STOPS):
                        a = means[b, s, h, i]
                        rows.append(
                            [
                                base,
                                sigma,
                                cap,
                                side,
                                stop,
                                a[0],
                                a[1],
                                a[3],
                                a[2] / norm[b, s],
                                a[4] / norm[b, s],
                            ]
                        )
    table(
        "terminal.tsv", "base sigma cap side stopped mass bias_before bias_after risk_before risk_after", rows
    )


if __name__ == "__main__":
    if "measure" in sys.argv:
        measure()
    report()
