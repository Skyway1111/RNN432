"""Post-hoc error decomposition at the last cap. Only locked forecasts are used."""

import hashlib
import sys
from time import process_time

import numpy as np
import report
from boundary import DST, PANEL, SMOKE, START, cohort, spec
from experiment import STRATA, oriented
from gap import geometry, multiplicity, pack, predict
from reference import SIGMAS, classify
from scipy.special import ndtr, ndtri


def locked(a, b, s, j, w, f, r, cap, Y):
    pred, c, probs = predict(pack(w), f, r, cap, probs=True)
    assert pred == Y[b, s, j, -1, 0]
    return probs, c


def lock():
    out = {}
    limits = np.load(DST / "limits.npz")
    for a in PANEL:
        bases, n, caps, _ = spec(a)
        n = min(n, 24 if a else 48)
        Y = limits[f"y{a}"]
        f, r = geometry(multiplicity(caps[-1]))
        h = np.empty((bases, 2, n, 32), np.uint8)
        for b, s in np.ndindex(bases, 2):
            for j, w in cohort(a, b, s):
                if j == n:
                    break
                pred, c = locked(a, b, s, j, w, f, r, caps[-1], Y)
                h[b, s, j] = np.frombuffer(hashlib.sha256(pred.tobytes()).digest(), np.uint8)
        out[f"hashes{a}"] = h
    np.savez(DST / "rays.npz", **out)


def split(q, w, x, p, seed):
    rng = np.random.default_rng(seed)
    result = np.empty((2, len(x)), np.uint8)
    for half in range(2):
        for k in range(0, len(x), 512):
            sl = slice(k, k + 512)
            anchor = x[sl]
            rows = np.arange(len(anchor))
            v = (np.arange(STRATA) + rng.random((len(rows), STRATA))) / STRATA
            a = np.repeat(anchor.T[:, :, None], STRATA, axis=2)
            h = np.cbrt(v)
            a[p[sl], rows] = -ndtri(ndtr(-anchor[rows, p[sl]])[:, None] * h * h)
            a[q[sl], rows] = -ndtri(ndtr(-anchor[rows, q[sl]])[:, None] * h)
            _, labels = classify(w, np.ascontiguousarray(a.reshape(10, -1)), True)
            result[half, sl] = (labels.reshape(v.shape) == q[sl, None]).sum(1)
    return result


def groups(w, f, p, q, c):
    h = np.zeros((len(f), 16))
    for a in f[:, :10].T:
        h = np.maximum(h @ w[1].T + a[:, None] * w[0], 0.0)
    y = np.repeat(h @ w[2].T, 2, 0)
    upper = np.repeat(f[:, 13] > 0, 2)
    lead = np.diff(np.sort(y)[:, -2:], axis=1).ravel()
    weak = lead <= np.ptp(y, axis=1) * np.where(~upper & (p < q), 0.01, 0.02)
    win = y.argmax(1) == q
    assert win.sum() == c[1] and (win & weak).sum() == c[2]
    return np.where(win, weak.astype(int), 2)


def observe(s):
    hashes = np.load(DST / "rays.npz")
    limits = np.load(DST / "limits.npz")
    tic = process_time()
    out = {}
    for a in PANEL:
        bases, n, caps, nref = spec(a)
        n = min(n, 24 if a else 48)
        f, r = geometry(multiplicity(caps[-1]))
        x, p, q = oriented(f)
        h = hashes[f"hashes{a}"]
        Y = limits[f"y{a}"]
        labels = np.empty((bases, n, 2, len(q)), np.uint8)
        contributions = np.empty((bases, n, 6))
        for b in range(bases):
            for j, w in cohort(a, b, s):
                if j == n:
                    break
                pred, c = locked(a, b, s, j, w, f, r, caps[-1], Y)
                assert hashlib.sha256(pred.tobytes()).digest() == h[b, s, j].tobytes()
                g = groups(w, f, p, q, c)
                assert (pred[g == 0] == 1).all()
                labels[b, j] = split(q, w, x, p, [START + 700, a, b, j, s])
                err = pred - labels[b, j].mean(0) / STRATA
                contributions[b, j] = np.r_[
                    np.bincount(g, minlength=3), np.bincount(g, err, minlength=3)
                ] / len(q)
                if not a and j == 0 and b == 0:
                    from experiment import conditional_truth

                    check = conditional_truth(w, f, [START + 700, a, b, j, s])
                    np.testing.assert_array_equal(check, labels[b, j])
            if not a:
                print(
                    "100M conditional",
                    s,
                    b,
                    "j",
                    n,
                    "total CPU",
                    round(process_time() - tic, 2),
                    flush=True,
                )
        out[f"c{a}"] = labels
        out[f"g{a}"] = contributions
        print("conditional", s, a, "total CPU", round(process_time() - tic, 2), flush=True)
    np.savez_compressed(DST / f"probe{s}.npz", **out)


def score():
    frozen = np.load(DST / "limits.npz")
    truth = [np.load(DST / f"limitref{s}.npz") for s in range(2)]
    probe = [np.load(DST / f"probe{s}.npz") for s in range(2)]
    print(
        "Exploratory conditional decomposition. Sigma, training power (0=100M final), group, integration, placement, cross and total MSE in iid-cap units."
    )
    print(
        "Next expected single independent D per oriented ray / cap iid, integrated bias, placement bias, then integrated bias from secure, watched, loser and secure error rate"
    )
    for a in PANEL:
        bases, n, caps, nref = spec(a)
        n = min(n, 24 if a else 48)
        report.RNG = np.random.default_rng(START + 800)
        y = frozen[f"y{a}"][:, :, :n, -1, 0]
        obs = []
        for s in (0, 1):
            data = probe[s][f"c{a}"]
            q = data.mean(-1) / STRATA
            p = truth[s][f"counts{a}"][:, :n] / (nref // 2)
            risk = y[:, s, :, None] - q
            placement = q - p
            within = risk[..., 0] * risk[..., 1]
            context = placement[..., 0] * placement[..., 1]
            cross = risk[..., 0] * placement[..., 1] + risk[..., 1] * placement[..., 0]
            total = np.prod(y[:, s, :, None] - p, axis=-1)
            np.testing.assert_allclose(total, within + context + cross, rtol=1.0e-10, atol=1.0e-15)
            mean = p.mean(-1)
            denom = mean * (1 - mean) * nref / (nref - 1) / (caps[-1] // 2880)
            # Conditional Bernoulli variance from independent split moments.
            prod = (data[:, :, 0].astype(float) * data[:, :, 1]).mean(-1) / STRATA**2
            single = context + (q.mean(-1) - prod) / data.shape[-1]
            g = probe[s][f"g{a}"]
            np.testing.assert_allclose(g[..., 3:].sum(-1), risk.mean(-1), rtol=1.0e-10, atol=1.0e-12)
            obs.append(
                np.concatenate(
                    [
                        np.stack(
                            [
                                within,
                                context,
                                cross,
                                total,
                                single,
                                denom,
                                risk.mean(-1),
                                placement.mean(-1),
                            ],
                            -1,
                        ),
                        g,
                    ],
                    -1,
                )
            )
        z = report.resample(np.stack(obs, axis=1))
        ci = report.band(z[..., :5] / z[..., 5:6])
        for s, sigma in enumerate(SIGMAS):
            for b in range(bases + 2) if not a else [-1]:
                label = report.GROUPS[b]
                bias = z[0, b, s]
                print(
                    sigma,
                    a,
                    label,
                    *map(report.fmt, ci[:, b, s].T),
                    *np.round(bias[6:8], 6),
                    *np.round(bias[11:14], 6),
                    round(bias[11] / bias[8], 6),
                )


if __name__ == "__main__":
    if SMOKE or "lock" in sys.argv:
        lock()
    if SMOKE or "observe" in sys.argv:
        for s in (0, 1) if SMOKE else [int(sys.argv[-1])]:
            observe(s)
    if SMOKE or "score" in sys.argv:
        score()
