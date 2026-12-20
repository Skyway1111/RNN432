"""Conditional probes and cost data for the registered layouts."""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from az import field
from az.estimators import hybrid as h, refine
from geometry import cells, latin, limits, masses, models, nested, small_grid, sums, winners

HERE = Path(__file__).parent
FINAL = 2**30
BRANCH = np.array([h.EARLY, 1-h.EARLY])
ARRIVALS = np.arange(8)
COUNTS = h.POINTS
EDGES = np.array([0, 1, 4, 5, 6, 7, 8, 10])
KEYS = """G Gwork Pwork rows cells switches changed I V oracle occupancy cauchy loss pool short
          smallmid mid wide q0 q1 q2 single edge flatI flatV unaligned I3 I8 I16
          Rleaders Rchord Rhinge Rzero Ileaders Ichord Ihinge Izero""".split()


def large(seed, side, m=4):
    return h.lines(m*((ARRIVALS >= 4) == side), np.random.default_rng(seed))


def designs(g, seed, small):
    count = np.full(len(g.x), 5) if small else COUNTS[g.idx[:, 2]-2]
    designs = [cells(g, count), cells(g, count, 0.), cells(g, count, aligned=False),
               *(cells(g, n) for n in (3, 8, 16))]
    query = None if small else h.point_query(g, 2**48, np.random.default_rng(seed))
    return designs, query


def evaluate(w, g, designs, query, detail=True):
    n = len(g.x)
    small = g.x.shape[1] == 3
    age_rows = g.idx[:, 2]-2
    width = 1 if small else 8

    def rows(a):
        return sums(age_rows, np.broadcast_to(a, (n,)), width)

    full, *controls = winners(w, g, detail)
    m = masses(full, n)
    result = dict(G=rows(g.weight*(1-(1-m.sum(1))*g.tilt)/g.weight.sum()), rows=rows(1.))
    discrepancy = 0.
    if not small:
        z = refine.sweep(field.unpack(w, 16, 10), g.x, g.idx, h.HIGH)
        discrepancy = np.max(abs(m-z[:, :3]))
        if discrepancy >= 1e-8:
            raise ArithmeticError((discrepancy, np.unravel_index(abs(m-z[:, :3]).argmax(), m.shape)))
        price = h.points(w, g.x, query.spec, query.trial)[:, 1]
        result["Gwork"] = rows(z[:, 3]+h.LINE+h.SETUP/n)
        result["Pwork"] = rows(price+h.LINE+h.NODE*query.spec[:, 0]+h.SETUP/n)
    c = designs[0]
    f = c.intersect(full)
    w2 = c.weight**2
    I = w2*f.p*(1-f.p)
    V, loss = latin(f, c.weight, c.group)
    oracle = latin(nested(f), c.weight, c.group)[0]
    occ, cauchy = limits(f, c.weight, c.group)
    if V.sum()+1e-16 < oracle.sum() or oracle.sum()+1e-16 < cauchy.sum():
        raise ArithmeticError("nesting lower bound")
    q = g.widths[c.row, c.band]
    jumps = sums(f.cell, (f.left > 0).astype(int)+(f.right < 1), len(I))
    edge = c.group % 4 != 0
    parts = dict(cells=np.ones_like(I), switches=I > 0, I=I, V=V, oracle=oracle, occupancy=occ,
                 cauchy=cauchy, loss=loss, pool=latin(f, c.weight, np.zeros_like(c.group))[0],
                 short=I*(q < .1), smallmid=I*((q >= .1) & (q < .25)), mid=I*((q >= .25) & (q < .5)),
                 wide=I*(q >= .5), q0=I*(c.band == 0), q1=I*(c.band == 1), q2=I*(c.band == 2),
                 single=I*(jumps == 1), edge=I*edge)
    if detail:
        for name, alt in zip(("leaders", "chord", "hinge", "zero"), controls):
            proxy = c.intersect(alt)
            parts["R"+name] = w2*f.residual(proxy)
            parts["I"+name] = w2*proxy.p*(1-proxy.p)
        for name, grid in zip(("flatI", "unaligned", "I3", "I8", "I16"), designs[1:]):
            u = grid.intersect(full)
            ii = grid.weight**2*u.p*(1-u.p)
            result[name] = sums(age_rows[grid.row], ii, width)
            if name == "flatI":
                result["flatV"] = sums(age_rows[grid.row], latin(u, grid.weight, grid.group)[0], width)
    result.update({key: sums(age_rows[c.row], value, width) for key, value in parts.items()})
    result["changed"] = rows(sums(c.row, I > 0, n) > 0)
    byedge = np.stack([sums(c.group, parts[key], 11)[EDGES]
                       for key in ("cells", "switches", "I", "V", "oracle", "occupancy", "cauchy")], 1)
    return np.stack([result.get(key, np.zeros(width)) for key in KEYS], 1), byedge, discrepancy


def batch(age, layouts, root, small=False, detail=True, pilot=False):
    start = time.monotonic()
    weights = models(age, small)
    data = np.zeros((layouts, 5, 1 if small else 8, len(KEYS)))
    edges = np.zeros((5, 1 if small else 2, len(EDGES), 7))
    worst = 0.
    for i in range(layouts):
        for side in range(1 if small else 2):
            seed = [root, i, side]
            g = small_grid(seed) if small else large(seed, side)
            bank, query = designs(g, [root+1, i, side], small)
            for s, w in enumerate(weights):
                a, b, discrepancy = evaluate(w, g, bank, query, detail)
                data[i, s] += a
                edges[s, side] += b
                worst = max(worst, discrepancy)
        if (i+1) % 128 == 0:
            print("progress", age, i+1, "elapsed", round(time.monotonic()-start, 3), flush=True)
    name = ("small" if small else "large")+str(age)
    if not pilot:
        np.savez_compressed(HERE/(name+".npz"), values=data, keys=KEYS, edges=edges/layouts,
                            worst=worst, seed=root, detail=detail)
    print(name, "layouts", layouts, "seed", root, "full controls", detail,
          "sha256", hashlib.sha256(weights.tobytes()).hexdigest(),
          "max_sweep_diff", worst, "elapsed", round(time.monotonic()-start, 3), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        for age in (0, FINAL):
            batch(age, 4, 5480010, pilot=True)
            batch(age, 4, 5480012, small=True, pilot=True)
    elif cmd == "main":
        for age in (0, FINAL):
            batch(age, 512, 5480100)
    elif cmd == "ages":
        for t in range(20, 30):
            batch(2**t, 64, 5482000)
    elif cmd == "small":
        for age in (0, 2**24, 2**26, FINAL):
            batch(age, 256, 5486000, small=True)
    else:
        raise ValueError(cmd)
