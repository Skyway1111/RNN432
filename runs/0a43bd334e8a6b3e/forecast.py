"""Numeric forecast lock. No direct Monte Carlo references or comparison scores."""

from time import process_time
import sys

import numpy as np
import area, balance, center, data, flow, line, refine, rivals, study
from cohorts import LEVELS, weights, save, digest

from cohorts import METHOD


def lattice(w, n, fl=False):
    x, count = study.qmc_points(n)
    if not fl and x.shape[1] != count:
        return study.lattice(w, n)
    if fl:
        x = x.astype("f")
    assert count == x.shape[1] and x.flags.c_contiguous
    hits = np.array(
        [
            data.draws(v, count, 0, bits=32 if fl else 64, x=x)
            for v in w.reshape(-1, 432)
        ]
    )
    return hits.reshape(w.shape[:-1]) / count, 3000 * count


def predictions(w, n, core=False):
    cap = n * 900000
    t, p = center.layout(n)
    record = {}

    def add(name, y, cost, dense=None, active=None, stops=None):
        assert np.isfinite(y).all() and np.min(y) >= 0 and np.max(y) <= 1
        assert np.max(cost) <= cap or name in (
            "wide",
            "lattice4",
            "lattice8",
            "lattice8f",
        )
        record[name] = np.stack(
            np.broadcast_arrays(
                y,
                cost,
                (-1 if dense is None else dense),
                (-1 if active is None else active),
                (-1 if stops is None else stops),
            ),
            -1,
        )

    extra = {}

    def live(name, g, b=None):
        z, _, _ = center.compute(w, g, cap, blocks=b)
        add(
            name,
            z[..., 0],
            z[..., 1],
            z[..., 1],
            z[..., 1] - z[..., 3],
            len(g) - z[..., 2],
        )
        if name == "live":
            extra["live"] = z[..., 4:]

    live("live", t, p)
    old = area.geometry(n)
    if not core:
        live("fastcenter", old)
        live("plain", rivals.plain(n))
        live("single", rivals.unpaired(n))
        live("geometry", *center.layout(n, "geometry"))
    for name, grid, mode in (
        ("area", old, 0),
        ("center", old, 4),
        ("stationary", old, 3),
        ("fixed", t, 1),
        ("wide", t, 4),
    ):
        if core and name != "area":
            continue
        wide = name == "wide"
        z, _, _ = area.solve(
            w, grid, 32 * cap if wide else cap, mode, False, "wide" if wide else "sheet"
        )
        add(
            name,
            z[..., 0],
            z[..., 1],
            z[..., 1] + z[..., 13],
            z[..., 1],
            len(grid) - z[..., 2],
        )
        if wide:
            assert np.min(z[..., 2]) == len(t)
        if name == "area":
            extra["area"] = z[..., 3:13].astype("i")
    for name in () if core else ("points", "two"):
        z, _, _ = rivals.point_rule(w, n, kind=name)
        add(name, z[..., 0], z[..., 1], z[..., 1], z[..., 2], 0)
    y, c, _ = flow.eval_set(w, *flow.geometry(flow.multiplicity(cap)), cap)
    add("flow", y, c[..., 0], c[..., 0])
    k = LEVELS.index(n)
    geom = line.geometry(k)
    y, c, _ = line.solve(w, geom, line.schedule(k), cap, trace=True)
    add("line", y, c[..., 0], c[..., 0], c[..., 10], len(geom) - c[..., 1])
    rows = []
    data.setup_rank()
    for a in w.reshape(-1, 432):
        pred, cost, info = refine.solve(data.as_tuple(a), cap)
        done, allrows, dense, *_ = info
        rows.append([pred, cost, dense, cost, allrows - done])
    add("refine", *np.array(rows).T.reshape(5, *w.shape[:-1]))
    if core:
        values = np.stack([record[key] for key in METHOD[:5]], -2)
        return dict(pred=values[..., 0], work=values[..., 1:].astype("i"))
    for mult in (1, 4, 8):
        y, cost = lattice(w, n * mult)
        add("lattice" + (str(mult) if mult != 1 else ""), y, cost, cost, None, 0)
    y, cost = lattice(w, n * 8, True)
    add("lattice8f", y, cost, cost, None, 0)
    a = np.stack([record[k] for k in METHOD], -2)
    assert a.shape == (*w.shape[:-1], len(METHOD), 5)
    return dict(pred=a[..., 0], work=a[..., 1:].astype("i"), **extra)


def run(g, quick=False):
    if quick:
        from explore import dev

        w = dev(2)
    else:
        w = weights(g)
    print("forecast", g, w.shape, digest(w), flush=True)
    for n in LEVELS:
        start = process_time()
        z = predictions(w, n)
        if not quick:
            save(f"f{g}_{n}", **z)
        diff = np.abs(z["pred"][..., 0] - z["pred"][..., METHOD.index("wide")])
        print(
            "n",
            n,
            "cpu",
            round(process_time() - start, 2),
            "stops",
            np.sum(z["work"][..., 3] > 0, axis=(0, 1, 2)),
            "FP64 max",
            diff.max(),
            flush=True,
        )


if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(0 if a == "quick" else int(a), a == "quick")
