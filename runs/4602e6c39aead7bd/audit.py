"""Check geometry, paths, symmetries, reference counts and repeat the decisive estimator."""

import ctypes as ct
from time import process_time

import flow
import numpy as np
import replay
from panels import (
    CAPS,
    HI,
    NAMES,
    NH,
    REF,
    ROOT,
    ROOTSEED,
    SCALE,
    SMOKE,
    STRATA,
    N,
    cohort,
    digest,
    direct,
    sample,
    unpack,
)
from predict import enforce, placements
from scipy.special import ndtr, ndtri
from score import archive

NA = 2 if SMOKE else 32
ARCHIVED = ct.CDLL(str(ROOT / ".cache/old/.cache/ref.so")).classify
ARCHIVED.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
ARCHIVED.restype = ct.c_int


def check_design():
    delta = []
    for k, B in enumerate(np.r_[CAPS, HI]):
        m = 2 << k
        f, r, u, pos = flow.layout(m, details=True)
        assert flow.multiplicity(B) == m
        assert np.array_equal(f, placements(k)[0])
        assert np.isfinite(f).all() and (f[:, 21:] > 0).all()
        assert np.all(np.sort(pos) == np.arange(10))
        up = f[:, 13].astype(bool)
        assert np.array_equal(up, (np.arange(len(f)) % 3 == 2))
        for high in [0, 1]:
            z = u[up == high]
            for h in [1, 2, 3]:
                np.testing.assert_allclose(np.mean(z**h, 0), 1 / (h + 1), rtol=0, atol=2e-14)
        p, q = replay.positions(f)
        t = np.where(up.repeat(2), pos[:, 2].repeat(2), q[np.arange(len(q)) ^ 1])
        for a, b in [(p, q), (p, t), (q, t)]:
            np.testing.assert_array_equal(
                np.bincount(10 * a + b, minlength=100).reshape(10, 10), m * (1 - np.eye(10))
            )
        if m % 8 == 0:
            idx = p * 100 + q * 10 + t
            assert len(np.unique(idx)) == 720 and np.all(np.unique(idx, return_counts=True)[1] == m // 8)
        v = replay.faces(r, u, pos)
        diff = np.abs(v - f)
        delta.append([diff[:, :15].max(), diff[:, 15:21].max(), diff[:, 21:].max()])
        assert (diff[:, :21] < 5e-7).all() and (diff[:, 21:] < 1e-5).all()
    print(
        "Third/fourth and tied amplitudes, shifted coordinates, bend absolute error vs SciPy",
        np.max(delta, axis=0),
    )
    print(
        "Exact ordered rank-pair counts and marginal degree 3 at all",
        len(delta),
        "rules. Full rank triple coverage from m=8.",
    )
    empty = np.zeros(432)
    for k, B in enumerate(CAPS):
        f, r = placements(k)
        ans, c, y = flow.eval_set(empty, f, r, 100000000, rays=True)
        _, q = replay.positions(f)
        np.testing.assert_array_equal(y, q == 0)
        assert abs(ans - 0.1) < 1e-8
        enforce(c, len(f), 100000000)
    print("All-zero readout tie, first-index rule and uncapped value 0.1 passed.")


def gauges(w, rng):
    a, r, o = unpack(w)
    s = rng.permutation(16)
    g = np.exp(rng.uniform(-1.5, 1.5, 16))

    def packed(a, r, o):
        return np.r_[a, r.ravel(), o.ravel()]

    return np.stack([packed(a[s], r[s][:, s], o[:, s]), packed(a * g, r * g[:, None] / g, o / g)])


def check_forecast(w):
    z = archive("forecast")
    np.testing.assert_array_equal(digest(w), z["weights"])
    p = z["y"][..., 0]
    c = z["counters"]
    diff = []
    for k, B in enumerate(CAPS):
        f, r, u, pos = flow.layout(2 << k, details=True)
        y, counts, _ = flow.eval_set(w, f, r, B)
        np.testing.assert_array_equal(y, p[..., k])
        np.testing.assert_array_equal(counts, c[..., k, :])
        enforce(counts, len(f), B)
        exact = replay.faces(r, u, pos)
        for b, s, j in np.ndindex(6, 2, NA):
            a = w[b, s, j]
            wide, cw, rw = flow.eval_set(a, f, r, B, wide=True, rays=True)
            val, c64, ray = replay.solve(unpack(a), f, r)[0](B)
            np.testing.assert_array_equal(c64, cw)
            assert abs(val - wide) < 2.0e-12 and np.max(np.abs(rw[: len(ray)] - ray)) < 1e-7
            highacc = replay.solve(unpack(a), exact, r)[0](B)[0]
            ours, cc, r32 = flow.eval_set(a, f, r, B, rays=True)
            assert flow.estimate(unpack(a), B) == (float(ours), int(cc[0]))
            gauge = gauges(a, np.random.default_rng([ROOTSEED + 600, b, j, s]))
            trans, other, _ = flow.eval_set(gauge, f, r, B)
            common = min(len(ray), np.count_nonzero(r32 >= 0))
            diff.append(
                (
                    abs(wide - val),
                    abs(wide - highacc),
                    abs(ours - val),
                    np.max(np.abs(r32[:common] - ray[:common])),
                    (cc != cw).any(),
                    *np.abs(ours - trans),
                    *(cc[0] != other[:, 0]),
                )
            )
    d = np.array(diff)
    print(
        "All primary calls bitwise replayed",
        p.size,
        "counters identical. Absolute differences on",
        len(d),
        "independent replays. Wide vs NumPy, layout approximation, f32 vs NumPy model & common rays, count mismatch, permutation, scaling, gauge work changes.",
    )
    print("max", d.max(0), "p99", np.percentile(d, 99, 0), "nonzero", np.count_nonzero(d, 0))
    assert d[:, 0].max() < 2.0e-12
    data = archive("high")
    assert np.array_equal(digest(w[:, :, :NH].copy()), data["weights"])
    for k, B in enumerate(HI):
        y, c, _ = flow.eval_set(w[:, :, :1].copy(), *placements(k + 4), B)
        np.testing.assert_array_equal(y, data["y"][:, :, :1, k, 0])
        np.testing.assert_array_equal(c, data["counters"][:, :, :1, k])
    print("First direction per sigma/base at all high budgets bitwise replayed.")


def numpy_gap(w, seed):
    f, _ = placements(3)
    x = f[:, :10].repeat(2, axis=0).astype(float)
    p, q = replay.positions(f)
    i = np.arange(len(x))
    rng = np.random.default_rng(seed)
    hits = []
    for _ in (0, 1):
        v = (rng.random((len(x), STRATA)) + np.arange(STRATA)) / STRATA
        xx = np.repeat(x[:, None, :], STRATA, 1)
        for slot, power in [(q, 1 / 3), (p, 2 / 3)]:
            xx[i, :, slot] = -ndtri(ndtr(-x[i, slot, None]) * v**power)
        labels = direct(w, xx.reshape(-1, 10).T).argmax(1)
        hits.append((labels.reshape(len(q), -1) == q[:, None]).sum(1))
    return hits


def reference_audit(w):
    import torch

    from az import model

    assert not torch.cuda.is_available()
    mismatch = np.zeros((2, 3), int)
    n = 8192
    for b, name in enumerate(NAMES):
        truth = archive(f"truth{b}")
        for s, sigma in enumerate(SCALE):
            original = model.noisy(model.load(name), sigma, N, ROOTSEED + b)
            np.testing.assert_array_equal(
                w[b, s], np.stack([np.concatenate([p.ravel() for p in v]) for v in original])
            )
            a = w[b, s, 0]
            xg = [ROOTSEED + 100, b, 0, s]
            rng = np.random.default_rng(xg)
            counts = np.zeros(2, int)
            for i in range(REF // n):
                x = rng.standard_normal((10, n))
                d = ARCHIVED(x.ctypes.data, n, *(v.ctypes.data for v in unpack(a)), None)
                counts[int(i >= REF // (2 * n))] += d
                if not i:
                    assert d == sum(direct(a, x).argmax(1) == np.argsort(x, axis=0)[-2])
            np.testing.assert_array_equal(truth["truth"][s, 0], counts)
            new = numpy_gap(a, [ROOTSEED + 300, b, 0, s])
            np.testing.assert_array_equal(new, truth["cond"][s, 0])
            for h, bits in enumerate((64, 32)):
                seed = int(np.random.default_rng([ROOTSEED + 601, b, s]).bit_generator.random_raw())
                hits, z, x = sample(a, n, seed=seed, bits=bits, trace=True)
                assert hits == sample(a, n, x=x, bits=bits) == sample(a, n, seed=seed, bits=bits)
                assert hits == np.sum(z[:, 0] == z[:, 1])
                yy = direct(a, x.astype(float)).argmax(1)
                labels = np.argsort(-x, axis=0, kind="stable")[1]
                tr = model.logits([original[0]], torch.tensor(x.T[None], dtype=torch.float64))
                mismatch[h] += [
                    np.sum(z[:, 0] != yy),
                    np.sum(z[:, 1] != labels),
                    np.sum(yy != tr[0].argmax(-1).numpy()),
                ]
    print(
        "az.model.noisy exact. Independent parent classifier full j0 panels",
        12 * REF,
        "and NumPy conditional rows",
        12 * 1440 * 2 * STRATA,
        "exact.",
    )
    print(
        "Native 64/32 vs NumPy float64 prediction, second, Torch disagreements on",
        12 * n,
        "each",
        mismatch.tolist(),
    )
    assert not mismatch[0].any()


if __name__ == "__main__":
    tic = process_time()
    check_design()
    w = cohort()
    check_forecast(w)
    reference_audit(w)
    print("Audit CPU", round(process_time() - tic, 3))
