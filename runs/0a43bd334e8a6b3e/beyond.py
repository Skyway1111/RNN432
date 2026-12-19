"""Exploratory timing above the last live cap for the faster published rivals."""

import os, sys

import numpy as np
import center, flow, line, wall
from cohorts import weights, save


def run(g, quick):
    w = weights(g, end=2 if quick else 192)
    rules = [
        (flow.geometry(flow.multiplicity(n * 900000)), n * 900000) for n in (12, 16)
    ]
    mark = line.geometry(4)
    param = line.schedule(4)
    cap = 14400000
    trials = [flow.eval_set(w, *grid, budget)[:2] for grid, budget in rules]
    trials.append(line.solve(w, mark, param, cap)[:2])
    pred = np.stack([y for y, c in trials], -1)
    paid = np.stack([c[..., 0] for y, c in trials], -1)
    rng = np.random.default_rng([2431820, g])
    table, p = center.layout(8)
    net = center.engine()
    r = 1 if quick else 3
    ns = np.empty((2, r, len(w), 4), int)
    counters = np.empty(12, "i")
    val = np.empty(16)
    for s in range(2):
        for j in range(r):
            for b in rng.permutation(len(w)):
                ptr = w[b, s, 1].ctypes.data
                for i in rng.permutation(4):
                    if i == 0:
                        dt = net(
                            ptr,
                            1,
                            table.ctypes.data,
                            len(table),
                            7200000,
                            p.ctypes.data,
                            val.ctypes.data,
                            None,
                        )
                    elif i < 3:
                        (a, c), cost = rules[i - 1]
                        dt = wall.tflow(
                            flow.engine(),
                            None,
                            0,
                            ptr,
                            1,
                            a.ctypes.data,
                            c.ctypes.data,
                            len(a),
                            cost,
                            flow.PRIMARY,
                            counters.ctypes.data,
                            val.ctypes.data,
                        )
                    else:
                        dt = wall.tline(
                            line.engine(),
                            ptr,
                            mark.ctypes.data,
                            len(mark),
                            param.ctypes.data,
                            cap,
                            val.ctypes.data,
                        )
                    ns[s, j, b, i] = dt
                    if i:
                        assert val[0] == pred[b, s, 1, i - 1]
    print(
        "live8, flow12, flow16, line16 us",
        g,
        np.median(ns, axis=(1, 2)) / 1000,
        flush=True,
    )
    if not quick:
        save(f"beyond{g}", pred=pred, paid=paid, ns=ns)


if __name__ == "__main__":
    cid = sorted(os.sched_getaffinity(0))[2]
    os.sched_setaffinity(0, {cid})
    for a in sys.argv[1:]:
        run(0 if a == "quick" else int(a), a == "quick")
