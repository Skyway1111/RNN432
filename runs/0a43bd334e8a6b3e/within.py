"""Independent FP64 variance integral under random inner nodes at the locked cuts."""

from time import process_time
import sys
import numpy as np
from scipy.special import ndtr, ndtri

import area, partition
from cohorts import LEVELS, save
from explore import dev
from follow import models


def reference(w, t):
    meta, d, _ = area.solve(w, t, 350000000, 4, True, "wide")
    assert np.all(meta[..., 2] == len(t))
    return d[..., :3].sum(-1)


def outer():
    """Uncapped FP64 centerline forecasts on the variance subset, with no reordering."""
    for g in range(3):
        w = np.ascontiguousarray(models(g)[:, :, :2])
        y = []
        for n in LEVELS:
            t = partition.structure(n)[0]
            wt = t[:, -1] / t[:, -1].sum()
            y.append(
                np.concatenate([reference(x, t) @ wt for x in np.array_split(w, 16)])
            )
        save(f"outer{g}", pred=np.stack(y, -1))


def cuts(n):
    tab, p, count, _ = partition.structure(n)
    grid = partition.grids(np.ascontiguousarray(dev(48, 2427200)), tab, p)
    weights = tab[:, 21] / tab[:, 21].sum()
    m = np.repeat(count, 16)[: len(tab)]
    pieces = []
    for kind, proxy in zip(partition.TYPES[:3], (grid, None, None)):
        if kind == "uniform":
            data = (partition.geometry(tab)[2] / tab[:, 16, None], count)
            mass = (np.arange(m.max()) < m[:, None]) / m[:, None]
        else:
            data = partition.boundaries(tab, count, proxy)
            mass = data[-1]
        first = partition.pack(tab, p, count, *partition.sample(n, data, 0))
        np.testing.assert_array_equal(first, partition.layout(n, "first_" + kind)[0])
        line = np.repeat(np.arange(len(m)), m)
        starts = np.cumsum(m) - m
        prob = mass[mass > 0]
        assert len(prob) == len(line)
        stop = mass.cumsum(1)
        stop[np.arange(len(m)), m - 1] = 1
        u = ndtr(tab[np.arange(len(m)), tab[:, 12].astype(int)])
        x = ndtri(u[line] + tab[line, 16] * stop[mass > 0])
        final = starts + m - 1
        x[final] = tab[:, 17]
        t = tab[line].copy()
        before = np.roll(x, 1)
        before[starts] = tab[np.arange(len(m)), tab[:, 12].astype(int)]
        t[np.arange(len(t)), t[:, 12].astype(int)] = before
        t[:, 17] = x
        assert np.all(x > before)
        np.testing.assert_allclose(
            (ndtr(x) - ndtr(before)) / t[:, 16], prob, atol=1e-12
        )
        pieces.append((t, prob, starts))
    return tab, weights, pieces


def measure(w, geometry):
    tab, weights, pieces = geometry
    ref = reference(w, tab)
    values = []
    worst = 0
    for t, prob, starts in pieces:
        h = reference(w, t)
        assert h.min() > -1e-10 and (h - prob).max() < 1e-9
        # The sum over subintervals must reproduce the full line at each learner.
        diff = abs(np.add.reduceat(h, starts, axis=-1) - ref).max()
        worst = max(worst, diff)
        assert diff < 1e-6, diff
        variance = np.add.reduceat(h * (prob - h), starts, axis=-1)
        values.append(np.stack((variance.mean(-1), variance @ (weights**2)), axis=-1))
    return np.stack(values, -2), worst


def run(quick):
    ws = [dev(2)[:2]] if quick else [models(g)[:, :, :2] for g in range(3)]
    for n in (1, 8) if quick else LEVELS:
        start = process_time()
        geom = cuts(n)
        for g, w in enumerate(ws):
            parts = []
            err = []
            for i in range(0, len(w), 8):
                v, check = measure(np.ascontiguousarray(w[i : i + 8]), geom)
                parts.append(v)
                err.append(check)
            print(
                "variance integral group",
                g,
                "cap",
                n,
                "max full-line discrepancy",
                max(err),
                "CPU",
                round(process_time() - start, 2),
                flush=True,
            )
            if not quick:
                save(f"variance{g}_{n}", v=np.concatenate(parts), check=np.array(err))


if __name__ == "__main__":
    if "outer" in sys.argv:
        outer()
    else:
        run("quick" in sys.argv)
