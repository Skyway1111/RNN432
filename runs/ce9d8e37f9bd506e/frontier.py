"""Check the cost crossover on fresh grids. No estimates are stopped."""
import sys

import numpy as np

from az import field
from az.estimators import hybrid as h, refine
from geometry import cells, latin, masses, models, sums, winners
from study import FINAL, HERE, large

REPS = (1536, 512)
OPTIONS = (3, 4, 5, 6, 7, 8, 9)
EXTRA = 192


def policies(g, i, side):
    k = g.idx[:, 2]-2
    for option in (0, *OPTIONS) if i < EXTRA else (0,):
        count = option or h.POINTS[k]
        rng = np.random.default_rng([5487101, side, option, i])
        spec, trials = h.trials(g.x, g.idx, g.widths, rng, count, .65, "edge")
        yield cells(g, count), spec, trials


def acquire(pilot):
    out = {}
    weights = models(FINAL)
    for side in range(2):
        n = 3 if pilot else REPS[side]
        values = np.empty((n, 5, 4, 6))
        extra = np.empty((min(n, EXTRA), 5, 4, len(OPTIONS), 2))
        for i in range(n):
            g = large([5487299 if pilot else 5487100, i, side], side)
            k = g.idx[:, 2]-2-side*4
            binned = lambda x: sums(k, x, 4)
            size = len(g.x)
            bank = list(policies(g, i, side))
            for s, w in enumerate(weights):
                full = winners(w, g, False)[0]
                ref = refine.sweep(field.unpack(w, 16, 10), g.x, g.idx, h.HIGH)
                mass = masses(full, size)
                if np.max(abs(mass-ref[:, :3])) >= 1e-8:
                    raise ArithmeticError("band disagreement")
                score = binned((1-(1-mass.sum(1))*g.tilt)/size)
                gc = binned(ref[:, 3]+h.LINE+h.SETUP/size)
                for j, (c, spec, trials) in enumerate(bank):
                    pc = binned(h.points(w, g.x, spec, trials)[:, 1]+h.LINE+h.NODE*spec[:, 0]+h.SETUP/size)
                    f = c.intersect(full)
                    K = k[c.row]
                    v = sums(K, latin(f, c.weight, c.group*4+K)[0], 4)
                    if j == 0:
                        v_shared = sums(K, latin(f, c.weight, c.group)[0], 4)
                        diag = sums(K, c.weight**2*f.p*(1-f.p), 4)
                        values[i, s] = np.stack([score, gc, pc, v, v_shared, diag], 1)
                    else:
                        extra[i, s, :, j-1] = np.stack([pc, v], 1)
            if (i+1) % 256 == 0:
                print("crossover", side, i+1, flush=True)
        out[f"v{side}"] = values
        out[f"options{side}"] = extra.mean(0)
    if not pilot:
        np.savez_compressed(HERE/"frontier.npz", **out)


def measure(values):
    g, gc, pc, v, shared, iid = np.moveaxis(values, -1, 0)
    base = np.concatenate((g, g.sum(-1, keepdims=True)), -1)
    x = base-base.mean(0)
    add = lambda a: np.concatenate((a, a.sum(-1, keepdims=True)), -1)
    return np.stack([x, x*x, add(gc), add(pc), np.concatenate((v, shared.sum(-1, keepdims=True)), -1),
                     add(iid)], -1)


def score():
    from score import bounds
    with np.load(HERE/"frontier.npz") as z:
        for side in range(2):
            data, policy = z[f"v{side}"], z[f"options{side}"]
            stats = measure(data)
            count = len(data)
            def parts(a):
                x, xx, gc, pc, v, iid = np.moveaxis(a, -1, 0)
                return (xx-x*x)*count/(count-1), gc, pc, v, iid

            def pooled(var, gc, pc, v):
                return np.sum(pc*(var+v), -2)/np.sum(gc*var, -2)

            def contrasts(x):
                var, gc, pc, v, _ = parts(x)
                start = (pc*(var+v)/(gc*var))[..., -1]
                return np.concatenate((pooled(var, gc, pc, v), start), -1)

            ci, crit = bounds(stats, contrasts, 5489005+side)
            print("Exploratory branch", side, "layouts", count, "joint 95% per branch critical", crit)
            print("A: k separately, branch with mixed Latin, branch s0..4")
            print(ci.round(6))
            var, gc, pc, v, iid = parts(stats.mean(0))
            print("arrival rows then whole branch columns: no jitter, Latin, independent, V/G, work ratio, A s0..4")
            print(np.column_stack((pooled(var, gc, pc, v*0), pooled(var, gc, pc, v), pooled(var, gc, pc, iid),
                                  v.sum(0)/var.sum(0), pc.sum(0)/gc.sum(0), (pc*(var+v)/(gc*var)).T)).round(5))
            cost, jitter = np.moveaxis(policy, -1, 0)
            print("fixed counts 3..9 per k, other policy means over", EXTRA, "layouts")
            print((np.sum(cost*(var[:, :4, None]+jitter), axis=0)/
                   np.sum(var[:, :4]*gc[:, :4], axis=0)[:, None]).round(5))


if __name__ == "__main__":
    if sys.argv[1] == "frontier-score":
        score()
    else:
        acquire(sys.argv[1] == "frontier-pilot")
