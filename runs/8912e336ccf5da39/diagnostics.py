"""Secondary diagnostics. Uses locked forecasts only, no parameter estimation."""

import sys

import gap
import numpy as np
from audit import direct
from experiment import COND, METHODS, STRATA, digest, oriented, policies
from reference import REF, SIGMAS, weights
from report import CAP, DEV, DST, GROUPS, K, band, fmt, load, resample


def work(c):
    fields = dict(zip(gap.COUNTERS, np.moveaxis(c.astype(np.int64), -1, 0)))
    n = fields["k1"] + fields["k2"] + fields["k3"]
    total = (
        2048
        + 3506 * fields["faces"]
        - 16 * fields["skipped"]
        + fields["setup"]
        + 372 * n
        + 52 * fields["steps"]
        + 16 * fields["second_inputs"]
        + 10 * fields["exceptions"]
        + 16 * fields["impulse_steps"]
        + fields["scan_ops"]
        + fields["split_ops"]
    )
    np.testing.assert_array_equal(total, fields["ops"])
    assert (total <= CAP).all()
    print(
        "Every primary charge reconstructed",
        total.size,
        "overruns",
        int((total > CAP).sum()),
        "minimum headroom",
        np.min(CAP - total, axis=(0, 1, 2)),
    )


def components(src, data):
    """Half A vs B products avoid treating either noisy reference as exact."""
    q = data["cond"].mean(-1) / STRATA
    p = data["truth"][:, :, : q.shape[2]] / (REF // 2)
    x = q - p
    print(
        "7.2M model error accounting on conditional subset. Risks normalized by full-cap iid MSE."
    )
    print(
        "sigma group method integration, placement, cross, total ratios [95%], gap bias and placement bias"
    )
    indices = [METHODS.index(m) for m in ("gap", "plain", "straight", "full")]
    y = src["y"][:, :, : q.shape[2], -1, indices]
    a = y - q[..., 0, None]
    b = y - q[..., 1, None]
    u = x[..., 0, None]
    v = x[..., 1, None]
    ref = p.mean(-1)
    denom = (ref * (1 - ref) * REF / (REF - 1) / K[-1])[..., None]
    boot = resample(
        np.stack(
            np.broadcast_arrays(
                a * b, u * v, a * v + b * u, (a + u) * (b + v), 0.5 * (a + b), 0.5 * (u + v), denom
            ),
            -1,
        )
    )
    ci = band(boot[..., :4] / boot[..., 6:7])
    np.testing.assert_allclose(boot[..., :3].sum(-1), boot[..., 3], rtol=1.0e-9, atol=1.0e-15)
    for s, sigma in enumerate(SIGMAS):
        for k, i in enumerate(indices):
            for g, label in enumerate(GROUPS):
                if k and g != 7:
                    continue
                print(
                    sigma,
                    label,
                    METHODS[i],
                    *(fmt(x) for x in ci[:, g, s, k].T),
                    *np.round(boot[0, g, s, k, 4:6], 6),
                )


def attribution(src, data):
    runs = policies(int(CAP[-1]))
    f = runs[0][0]
    x, p, q = oriented(f)
    upper = np.repeat(f[:, 13] > 0, 2)
    third = np.where(upper, np.repeat(f[:, 12], 2), q[np.arange(len(q)) ^ 1])
    labels = ("secure", "watched", "max", "third", "outside")
    names = ("gap", "plain", "straight", "bend", "full")
    sums = np.zeros((2, 2, len(labels), 1 + 2 * len(names)))
    for b, s, j in np.ndindex(*data["cond"].shape[:3]):
        w = weights(b, j, s, DEV)
        hi = direct(w, f[:, :10])[0]
        a = np.repeat(hi, 2, 0)
        winner = a.argmax(1)
        watch = np.diff(np.sort(a)[:, -2:]).ravel() <= np.ptp(a, axis=1) * np.where(
            ~upper & (p < q), 0.01, 0.02
        )
        group = np.select([winner == q, winner == p, winner == third], [watch.astype(int), 2, 3], default=4)
        assert (group == 1).sum() == src["counters"][b, s, j, -1, 2]
        left, right = data["cond"][b, s, j] / STRATA
        z = [np.ones(len(x))]
        for name in names:
            _, _, y = gap.predict(gap.pack(w), *runs[METHODS.index(name)], probs=True)
            np.testing.assert_array_equal(digest(y), src["hashes"][b, s, j, COND.index(name)])
            z.extend([(y - left) * (y - right), y - 0.5 * (left + right)])
        for i, arr in enumerate(z):
            sums[s, :, :, i] += np.bincount(5 * upper + group, arr, minlength=10).reshape(2, 5)
    print(
        "7.2M initially winning slot and probability errors, conditional j cohort. MSE, bias pairs for",
        *names,
    )
    for s, side, g in np.ndindex(*sums.shape[:3]):
        group = sums[s, side, g]
        print(
            SIGMAS[s],
            ("lower", "upper")[side],
            labels[g],
            int(group[0]),
            *np.round(group[1:] / max(group[0], 1.0), 7),
        )


def paired(src, ref):
    p = ref["truth"].sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    y = src["y"]
    m = (y - p[..., None, None]) ** 2 - v[..., None, None] / REF
    z = resample(m)
    print("Pooled gap/control paired MSE ratios, pointwise 95%, columns in ascending budget order")
    for s, sigma in enumerate(SIGMAS):
        for k, name in enumerate(METHODS[1:], 1):
            ci = band(z[:, -1, s, :, 0] / z[:, -1, s, :, k])
            print(sigma, name, *map(fmt, ci.T))
    print("Paired scale contrast, pooled MSE vs independent iid at both caps. One difference for each b,j")
    diff = ((y[:, 1, :, :, 0] - y[:, 0, :, :, 0]) - np.diff(p, axis=1)[:, 0, :, None]) ** 2
    both = v.sum(1)[..., None]
    ratio = resample(np.stack([diff - both / REF, both / K], axis=-1)[:, None])
    print(*map(fmt, band(ratio[:, -1, 0, :, 0] / ratio[:, -1, 0, :, 1]).T))
    print(
        "Cutoff effects by group and budget. Count, mean loss and win cutoffs, corrected MSE ratios for gap, legacy, full"
    )
    for s, k in np.ndindex(2, 4):
        for name, sl in (("all", slice(None)), ("s1", slice(2, 3))):
            cuts = src["cuts"][sl, s, :, k, 0]
            hit = cuts.sum(-1) > 0
            if hit.any():
                risk = m[sl, s, :, k][hit].mean(0) * K[k] / v[sl, s][hit].mean()
                print(
                    SIGMAS[s],
                    CAP[k],
                    name,
                    hit.sum(),
                    *np.round(cuts[hit].mean(0), 1),
                    *np.round([risk[METHODS.index(x)] for x in ("gap", "legacy", "full")], 4),
                )


if __name__ == "__main__":
    with np.load(DST / "forecast.npz") as z:
        work(z["counters"])
    if "work" not in sys.argv:
        src, data = load()
        paired(src, data)
        components(src, data)
        attribution(src, data)
