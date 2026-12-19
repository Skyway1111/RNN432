"""Read the packed geometry and replay every gate from scratch on sampled models."""

import sys
import numpy as np

from cohorts import LEVELS
from partition import evaluate, layout, TYPES, structure, TMP, HERE
from explore import dev
import data


def unpack(n, key):
    tab, p, m, _ = structure(n)
    raw, count, _ = layout(n, key)
    assert np.array_equal(count, m)
    start = 0
    inputs = []
    for i, (k, a) in enumerate(zip(p, m)):
        assert tuple(raw[start : start + 2]) == (k, a)
        start += 2
        end = start + k * 16
        x0 = raw[start:end].reshape(k, 16)
        start = end + a * (12 - k) * 16
        rest = raw[end:start].reshape(a, 12 - k, 16)
        x = np.concatenate([np.broadcast_to(x0, (a, k, 16)), rest], 1).transpose(
            0, 2, 1
        )
        t = tab[16 * i : 16 * i + 16]
        j = np.arange(len(t))
        v = x[:, j, :10].copy()
        assert (
            v[:, j, t[:, 12].astype(int)] >= t[j, t[:, 12].astype(int)] - 1e-6
        ).all()
        v[:, j, t[:, 12].astype(int)] = t[j, t[:, 12].astype(int)]
        assert (v == t[None, :, :10].astype("f")).all()
        np.testing.assert_allclose(
            x[:, j, 11].sum(0), t[:, 21] / tab[:, 21].sum(), atol=1e-9
        )
        inputs.append(x)
    assert start == len(raw)
    return inputs


def check(n, key, ws):
    inputs = unpack(n, key)
    tab, count, paid = layout(n, key)
    skip = np.empty(len(ws), "i")
    y, codes, _ = evaluate(ws, tab, count, True, skip)
    np.testing.assert_array_equal(evaluate(ws, tab, count)[0], y)
    p = np.concatenate(
        [np.full((len(x), 16), int(k)) for x, k in zip(inputs, structure(n)[1])]
    ).ravel()
    first = np.concatenate(
        [
            np.broadcast_to((np.arange(len(x)) == 0)[:, None], (len(x), 16))
            for x in inputs
        ]
    ).ravel()
    x = np.concatenate(inputs).reshape(-1, 12).astype(float)
    label = np.argsort(x[:, :10], 1)[:, -2]
    ties = np.sum((x[:, 11] > 0) & (label != x[:, 10]))
    diff = []
    for a, w in enumerate(ws):
        wi, wh, wo = data.as_tuple(w)
        z = np.zeros((len(x), 16))
        inactive = 0
        for j in range(10):
            if j > 1:
                inactive += 16 * np.sum(z[(j > p) | first] == 0)
            z = (z @ wh.T + x[:, j, None] * wi).clip(0)
        inactive += 10 * np.sum(z == 0)
        correct = (z @ wo.T).argmax(1) == x[:, 10]
        actual = np.unpackbits(codes[a].view("u1"), bitorder="little")
        diff.append(
            [
                abs(correct @ x[:, 11] - y[a]),
                np.sum((correct != actual) & (x[:, 11] > 0)),
                abs(skip[a] - inactive),
            ]
        )
    maxerr = np.max(diff, axis=0)
    print(
        "independent",
        n,
        key,
        "paid",
        paid,
        "queries",
        len(x) * len(ws),
        "label disagreements",
        ties,
        "max prediction, decisions, inactive",
        maxerr,
        flush=True,
    )
    assert maxerr[0] < 0.002 and maxerr[1] < 6 and maxerr[2] < 200 and ties < 3


if __name__ == "__main__":
    if "again" in sys.argv:
        with (
            np.load(TMP / "switchagain.npz") as x,
            np.load(HERE / "partition.npz") as y,
        ):
            assert set(x) == set(y)
            for k in y:
                np.testing.assert_array_equal(x[k], y[k])
            print("all", len(y.files), "switch grids reproduced")
    w = np.ascontiguousarray(dev(1, 2427500)[:, 1, 0])
    if "test" in sys.argv:
        from follow import models

        w = np.concatenate([models(g)[::32, 1, 0] for g in range(3)])
    for n in LEVELS:
        for key in TYPES:
            check(n, key, w)
