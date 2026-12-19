"""Post hoc repeat at the smallest budget with six independent outer candidate pools."""

import sys
from time import process_time
import numpy as np
import center, choose, layout, partition
from cohorts import save
from explore import dev, proxy
from follow import models


def rematch(w, target, seed, quick):
    count = 8 if quick else 48
    pool = layout.options(0, choices=count, seed=seed, scheme="boost")
    width = choose.profiles(pool).shape[-1] + target.size
    g = np.empty((1, 146, count, width), "f")
    choose.calculate(0, w, target, g, count, seed=seed)
    ranks = []
    for b in range(2 if quick else 8):
        ix, residue = choose.optimize(g[0], [2424800, 1, b])
        t = layout.build(ix, choices=count, seed=seed, scheme="boost")
        ranks.append((np.linalg.norm(residue) ** 2 / t[:, -1].sum() ** 2, b, ix, t))
    ordered = sorted(ranks)
    for item in ordered:
        peak = center.compute(w, item[3])[0][..., 1].max()
        if peak <= 896000 or quick:
            return (*item, peak)
    best = ordered[0]
    return (*best, center.compute(w, best[3])[0][..., 1].max())


def run(quick):
    start = process_time()
    w = dev(2 if quick else 96, 2420700)
    inner = dev(2 if quick else 48, 2427200)
    target = proxy(w, 2 if quick else 32)
    test = (
        [w[:2]]
        if quick
        else [np.ascontiguousarray(models(g)[:, :, :2]) for g in range(3)]
    )
    pred = [[] for _ in test]
    specs, ids = [], []
    for seed in range(2428100, 2428100 + (1 if quick else 6)):
        score, init, ix, t, peak = rematch(w, target, seed, quick)
        tables = partition.train(1, inner, quick, table=t)
        _, _, c, paid = partition.allocation(1, t)
        assert 0 < paid <= 900000
        specs.append((seed, score, init, peak, paid))
        ids.append(ix)
        for g, x in enumerate(test):
            live = center.compute(x, t, 900000)[0]
            y = [live[..., 0], live[..., 1], len(t) - live[..., 2]]
            for kind in partition.TYPES[:3]:
                y.append(partition.evaluate(x, tables[kind + "1"], c)[0])
            pred[g].append(np.stack(y, -1))
        print(
            "new pool",
            seed,
            "start",
            init,
            "peak",
            peak,
            "elapsed CPU",
            round(process_time() - start, 2),
            flush=True,
        )
    if not quick:
        save(
            "pools",
            metadata=np.array(specs),
            indices=np.array(ids),
            **{f"group{g}": np.stack(a) for g, a in enumerate(pred)},
        )


if __name__ == "__main__":
    run("quick" in sys.argv)
