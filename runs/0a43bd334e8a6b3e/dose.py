"""Exploratory attenuation of the chord and sham, stratified by arrival rank."""

from time import process_time
import sys

import numpy as np
import balance, center, data, treatment
from center import P, I, TMP
from cohorts import save, read, weights

fit = data.native(TMP / "dose.so", "predict_doses", (P, P, I, P, P, P))
test = data.native(TMP / "dose.so", "direct_doses", (P, P, I, P, P, P, P))


def predict(w, t):
    ix, rate, _ = treatment.policy(w)
    y = np.zeros((2, 3, 7))
    fit(
        w.ctypes.data,
        t.ctypes.data,
        len(t),
        ix.ctypes.data,
        rate.ctypes.data,
        y.ctypes.data,
    )
    return y / t[:, -1].sum()


def hits(w, x, details=False):
    ix, rate, _ = treatment.policy(w)
    z = np.zeros((2, 3, 128), "i")
    raw = np.empty(len(x), "i") if details else None
    test(
        w.ctypes.data,
        x.ctypes.data,
        len(x),
        ix.ctypes.data,
        rate.ctypes.data,
        z.ctypes.data,
        None if raw is None else raw.ctypes.data,
    )
    assert z.sum() == len(x)
    return z, raw


def pilot():
    from explore import dev

    x = np.random.default_rng(2428900).standard_normal((4096, 10))
    t, _ = center.layout(8)
    for w in dev(1)[:, 1, 0]:
        _, raw = hits(w, x, True)
        _, old = treatment.direct(w, x, True)
        np.testing.assert_array_equal(old, (raw & 1) | ((raw >> 4) & 6))
        expected = treatment.conditional(w, t)[0][:3]
        pred = predict(w, t).sum((0, 1))[[0, 5, 6]]
        np.testing.assert_allclose(pred, expected, atol=1e-12, rtol=0)
    print("dev exact full-dose signs, aggregate precision <1e-12")


def forecasts():
    t, _ = center.layout(8)
    net = weights(2)[:, :2, 0]
    y = np.array([[predict(a, t) for a in pair] for pair in net])
    original = read("policy")["f"][:, :2, -1, :3]
    np.testing.assert_allclose(
        y.sum((2, 3))[..., [0, 5, 6]], original, atol=1e-12, rtol=0
    )
    den = balance.roles(t)[2] * t[:, 18:21]
    mass = (
        np.stack([den[t[:, 12] < 9].sum(0), den[t[:, 12] == 9].sum(0)]) / t[:, -1].sum()
    )
    save("doseplans", mass=mass, forecasts=y)


def readout():
    w = weights(2)[:, :2, 0]
    out = w[..., 272:].reshape(192, 2, 10, 16)
    p = read("policy")["f"][:, :2, -1]
    index = p[..., [5, 7]].astype(int)
    col = np.take_along_axis(out, index[:, :, None, :], axis=-1)
    save("columns", cols=col)


def simulate():
    start = process_time()
    out = np.zeros((192, 2, 2, 2, 3, 128), "i")
    for b, pair in enumerate(weights(2)[:, :2, 0]):
        for arm, w in enumerate(pair):
            for h in (0, 1):
                x = np.random.default_rng([2437800, b, arm, h]).standard_normal(
                    (65536, 10)
                )
                out[b, arm, h], _ = hits(w, x)
        if (b + 1) % 48 == 0:
            print(
                "small-dose simulation",
                b + 1,
                "cpu",
                round(process_time() - start, 2),
                flush=True,
            )
    save("dosecounts", counts=out)


def repeat():
    # Independent FP64 recurrence and running top-four calculation.
    prior = read("effects")["counts"][..., :8]
    out = np.zeros_like(prior)
    code = np.arange(128)
    cells = (code & 1) | ((code >> 4) & 6)
    for b, models in enumerate(weights(2)[:, :, 0]):
        for arm, w in enumerate(models):
            for h in (0, 1):
                x = np.random.default_rng([2437000, b, arm, h]).standard_normal(
                    (2**17, 10)
                )
                c, _ = hits(w, x)
                np.add.at(out[b, arm, h], cells, c.sum((0, 1)))
        if (b + 1) % 48 == 0:
            print(
                "full edit replay",
                b + 1,
                "half total variation",
                abs(out[: b + 1] - prior[: b + 1]).sum() // 2,
                flush=True,
            )
    print(
        "full edit replay",
        int(out.sum()),
        "joint counts",
        "max cell",
        abs(out - prior).max(),
    )
    np.testing.assert_array_equal(out, prior)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        dict(
            quick=pilot, lock=forecasts, truth=simulate, readout=readout, repeat=repeat
        )[a]()
