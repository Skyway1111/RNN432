"""Exploratory controls for unequal stopping and assignment choice. No references read."""

import sys
from time import process_time

import area
import numpy as np
from study import CASES, LEVELS, NL, read, save, weights, whole

import data


def prefix(ws, n, count):
    tab = whole(n)
    B = area.LEVEL * n
    use = np.arange(len(tab)) < count[..., None]
    pred = []
    spent = []
    for mode in (0, 4):
        out, p, _ = area.solve(ws, tab, 2 * B, mode, detailed=True)
        assert (out[..., 2] == len(tab)).all()
        y = (p[..., :3] * tab[:, 18:21]).sum(-1)
        y = (y * use).sum(-1) / (tab[:, 21] * use).sum(-1)
        work = (p[..., 3] * use).sum(-1) + area.SETUP + len(tab) * area.GEOM
        pred.extend([np.clip(y, 0, 1), out[..., 0]])
        spent.extend([work, out[..., 1]])
    return np.stack(pred, -1), np.stack(spent, -1).astype(np.int32)


def batch(b):
    t = process_time()
    ws = weights(b)
    f = read(f"pred{b}")
    j = CASES.index("whole")
    assert f["weights"][0] == data.digest(ws)
    angles = []
    layouts = []
    for g, n in enumerate(LEVELS):
        count = f["done"][:, :, g, j]
        y, c = prefix(ws, n, count)
        np.testing.assert_allclose(y[..., 0], f["y"][:, :, g, j], rtol=0, atol=5e-14)
        assert np.all(c[..., 0] <= f["c"][:, :, g, j])
        for tag, k in [("whole", 1), ("whole_center", 3)]:
            idx = CASES.index(tag)
            done = f["done"][:, :, g, idx] == n * 110
            np.testing.assert_array_equal(y[..., k][done], f["y"][:, :, g, idx][done])
        angles.append((y, c))
        line = []
        for idx in range(12):
            grid = area.geometry(n, (idx,) * 4)
            out, _, _ = area.solve(ws[:, :NL].copy(), grid, n * area.LEVEL, 4)
            line.append(out[..., :3])
        layouts.append(np.stack(line, -2))
    y, c = [np.stack(z, 2) for z in zip(*angles)]
    line = np.stack(layouts, 2)
    save(
        f"compare{b}",
        y=y,
        c=c,
        line=line[..., 0],
        cost=line[..., 1].astype(np.int32),
        done=line[..., 2].astype(np.int32),
    )
    print("comparison cpu", b, round(process_time() - t, 2), flush=True)


if __name__ == "__main__":
    for b in map(int, sys.argv[1:]):
        batch(b)
