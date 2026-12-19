"""Replay forecasts, reference blocks, diagnostics and independent pooled arithmetic."""

import csv
import sys

import area
import numpy as np
from conditional import evaluate, panels
from observe import chunk, sparse
from predict import conditional
from replicate import copies, pcg
from resample import stack
from scipy.special import ndtri
from study import CASES, HIGH, LEVELS, NC, NH, OFFSET, OUT, REF, ROOT, N, read, weights
from timing import START, resize

import data
from az import model


def timing_check(b):
    for name, levels in (("time", LEVELS), ("large", HIGH)):
        x = read(f"{name}{b}")
        first, second, paid = [x[k] for k in ("initial", "second", "paid")]
        a, t = x["first_ns"], x["second_ns"]
        for s in range(2):
            for j, n in enumerate(levels):
                h = s, j
                np.testing.assert_array_equal(START * n, first[h])
                np.testing.assert_array_equal(resize(first[h], a[h]), second[h])
                np.testing.assert_array_equal(
                    np.maximum(second[h], resize(second[h], t[h])), paid[h]
                )


def trace(w, b):
    n = 8192
    wrong = []
    for bits, dtype in ((64, np.float64), (32, np.float32)):
        seed = OFFSET + 4500 + b * 2 + (bits == 32)
        x = np.empty((10, n), dtype)
        z = np.empty((n, 2), np.int32)
        h = np.empty(1, np.int32)
        data.iid(w.ctypes.data, 1, n, x.ctypes.data, seed, bits, True, z.ctypes.data, h.ctypes.data)
        assert h[0] == data.draws(w, n, seed, bits)
        xx = model.th.as_tensor(x.T, dtype=model.th.float64)
        g = model.logits([data.as_tuple(w)], xx[None])[0].argmax(1).numpy()
        wrong.append([int((z[:, 0] != g).sum()), int((z[:, 1] != np.argsort(x, axis=0)[-2]).sum())])
    assert wrong[0] == [0, 0]
    return wrong


def replay():
    data.setup_rank()
    model.th.set_num_threads(1)
    print("models.npz", data.digest(data.RAW), "array", data.digest(data.bases()))
    for b, name in enumerate(data.NAMES):
        ws = weights(b)
        s = b % 2
        j = b % NC
        w = ws[s, j]
        w0 = model.load(name)
        generated = model.noisy(w0, float(data.SIGMAS[s]), j + 1, ROOT + b)[j]
        np.testing.assert_array_equal(w, np.concatenate([v.ravel() for v in generated]))
        timing_check(b)
        for key, levels, W in ((f"pred{b}", LEVELS, ws), (f"high{b}", HIGH, ws[:, :NH])):
            f = read(key)
            assert f["weights"][0] == data.digest(W)
            y, c = f["y"], f["c"]
            for i, n in enumerate(levels):
                cap = n * area.LEVEL
                assert np.max(c[:, :, i]) <= cap
                pair = area.estimate(data.as_tuple(w), cap)
                np.testing.assert_array_equal(pair, [y[s, j, i, 0], c[s, j, i, 0]])
                if n == 2:
                    other, cost = data.controls(w[None], cap)
                    for g, label in enumerate(("gap", "rank")):
                        m = CASES.index(label)
                        assert y[s, j, i, m] == other[0, g] and c[s, j, i, m] == cost[0, g]
        t = read(f"ref{b}")
        h = chunk(ws, b, s, 0, False)
        np.testing.assert_array_equal(h, t["main"][s, : len(h)])
        if b == 0:
            h = chunk(ws[:, :NH], b, s, 0, True)
            np.testing.assert_array_equal(h, t["extra"][s, : len(h)])
        np.testing.assert_array_equal(
            pcg(copies(b)[s, j], [OFFSET + 6100, b, s, j]), read(f"pcg{b}")["hit"][s, j]
        )
        u = sparse(w, [OFFSET + 201, b, s, j, 0], True)
        np.testing.assert_array_equal(u, read(f"controls{b}")["sparse"][s, j, :, 0])
        pred = conditional(w[None])[0]
        q, l = panels(w, area.geometry(8), [OFFSET + 4000, b, s, j])
        z = evaluate(pred, q, l, area.geometry(8))
        np.testing.assert_allclose(z[0], read(f"cond{b}")["local"][s, j], rtol=0, atol=1e-15)
        print(
            "replayed",
            name,
            "s",
            s,
            "j",
            j,
            "hash",
            data.digest(ws),
            "torch output/label mismatches f64 and f32 per 8192",
            trace(w, b),
            flush=True,
        )


def table(name):
    with open(OUT / (name + ".tsv")) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_tables():
    bench = {
        (float(r["sigma"]), int(r["cap"]), r["denominator"]): float(r["area_ratio"])
        for r in table("bench")
        if r["base"] == "pool"
    }
    y = stack("pred", "y")
    counts = stack("ref", "main")
    paid = stack("time", "paid")
    f = np.longdouble
    worst = 0.0
    for a, sigma in enumerate(data.SIGMAS):
        # Direct binomial variance plus a linearized paired ratio standard error by base.
        h = counts[:, a].sum(-1).astype(f)
        p = h / REF
        v = h * (REF - h) / (f(REF) * (REF - 1))
        for g, B in enumerate(data.CAPS):
            x = y[:, a, :, g, 0].astype(f)
            err = (x - p) ** 2 - v / REF
            for label, n in (
                ("full", B // 2880),
                ("warm64", paid[:, a, g, 0, None]),
                ("warm32", paid[:, a, g, 1, None]),
            ):
                r = err.sum() / (v / n).sum()
                expected = bench[sigma, B, label]
                worst = max(worst, abs(r - expected))
                assert abs(r - expected) < 1e-8 * max(1, abs(r))
            bonf = []
            for method in ("gap", "rank"):
                rival = y[:, a, :, g, CASES.index(method)].astype(f)
                d = (x - rival) * (x + rival - 2 * p)
                q = v / (B // 2880)
                ratio = d.mean() / q.mean()
                influence = (d - ratio * q) / q.mean()
                se = np.sqrt(influence.var(1, ddof=1).sum() / N) / len(data.NAMES)
                bonf.append(float(ratio + ndtri(1 - 0.025 / 16) * se))
            print("analytic Bonferroni upper gap rank", sigma, B, np.round(bonf, 6))
    print("maximum direct vs printed pooled ratio error", float(worst))
    variation = table("variation")
    for r, t in zip(variation, table("metrics"), strict=True):
        lhs = float(r["bias_term"]) + float(r["centered"])
        rhs = float(t["full"])
        assert abs(lhs - rhs) < 2e-8 * max(1, abs(rhs))
    print("bias plus centered identities", len(variation))


def check_changes():
    import change

    y, c, ns, m = stack("change", "y", "c", "ns", "m")
    hist = stack("changes_ref", "hist")
    assert (c <= data.CAPS[:, None]).all()
    change.check_sampler()
    for b in range(len(data.NAMES)):
        ws = change.copies(b)
        assert data.digest(ws) == read(f"change{b}")["weights"][0]
        j = b % NH
        np.testing.assert_array_equal(change.observations(ws[j], b, j), hist[b, j])
        for g, cap in enumerate(data.CAPS):
            w = ws[j, (g + b) % 4]
            h = b, j, (g + b) % 4, g, 0
            np.testing.assert_array_equal(area.estimate(data.as_tuple(w), int(cap)), (y[h], c[h]))
            for k, times in enumerate(ns[b, g]):
                counts = m[b, g, k]
                for s, t in enumerate(times):
                    r = resize(counts[s], t)
                    if s:
                        r = np.maximum(counts[s], r)
                    np.testing.assert_array_equal(r, counts[s + 1])
    ratios = {
        (r["change"], int(r["cap"]), r["method"]): float(r["ratio"])
        for r in table("change")
        if r["base"] == "pool"
    }
    # Derive variance from counts of disagreement in either direction.
    totals = hist.sum(-2)
    codes = np.arange(16)
    worst = 0.0
    for label, pairs in zip(change.CHANGES, [[(0, 1)], [(2, 3)], [(0, 2), (1, 3)]], strict=True):
        risk, noise = 0.0, 0.0
        for i, j in pairs:
            a = (codes & (1 << i)) != 0
            d = (codes & (1 << j)) != 0
            plus = totals[..., d & ~a].sum(-1)
            minus = totals[..., a & ~d].sum(-1)
            obs = (plus - minus) / REF
            v = (plus + minus - REF * obs**2) / (REF - 1)
            loss = (y[:, :, j] - y[:, :, i] - obs[..., None, None]) ** 2
            risk += loss.mean((0, 1)) - v.mean() / REF
            noise += v.mean()
        for g, cap in enumerate(data.CAPS):
            for k, method in enumerate(change.METHODS):
                direct = risk[g, k] * (cap // 2880) / noise
                worst = max(worst, abs(direct - ratios[label, cap, method]))
    assert worst < 1e-8
    print(
        "replayed six quartet histograms and 24 accuracy estimates, max pooled change ratio error",
        worst,
    )


def check_api():
    import change

    total = 0
    for b, name in enumerate(data.NAMES):
        w = weights(b)
        for key, ws, levels in (
            ("pred", w, LEVELS),
            ("high", w[:, :NH], HIGH),
            ("repeat", copies(b), LEVELS),
            ("change", change.copies(b), LEVELS),
        ):
            f = read(f"{key}{b}")
            assert data.digest(ws) == f["weights"][0]
            y, c = f["y"][..., 0], f["c"][..., 0]
            for index in np.ndindex(ws.shape[:-1]):
                for g, n in enumerate(levels):
                    p, work = area.estimate(data.as_tuple(ws[index]), n * area.LEVEL)
                    h = (*index, g)
                    assert p == y[h] and work == c[h], (name, key, h, p, work, y[h], c[h])
                    total += 1
        print("single-model estimates and charges equal", name, "cumulative", total, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["api"]:
        check_api()
        sys.exit()
    replay()
    check_tables()
    check_changes()
