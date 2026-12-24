"""Continue one pair of ordinary learners from several ages on two new data streams."""
import sys
from pathlib import Path
from time import process_time

import numpy as np

from az.learner import advance
from az.panel import choices

AGES = (0, 1024, 2048, 4096, 6144)
END, STEP, CHUNK, CAP = 24576, 512, 128, 24064


def main(i, raw, out, ages=AGES, end=END):
    from az.learner import initial

    z = np.load(raw / f"train-{i}.npz")
    assert z["rules"][0] == "iid" and int(z["index"]) == i
    saved = z["states"][0]
    start = np.stack([initial(5620000 + i + j) for j in (0, 200)])
    clock = np.full((len(ages), 2, 2), CAP)
    acc = np.full((len(ages), 2, 2, end // STEP), np.nan)
    begin = process_time()
    for s in range(2):
        g = np.random.default_rng([5720000 + i, s])
        e = np.random.default_rng([5721000 + i, s])
        live, streak = {}, {}
        for t in range(0, end, CHUNK):
            for a, age in enumerate(ages):
                if t == age:
                    for r in range(2):
                        live[a, r] = (saved[r, age // STEP - 1] if age else start[r]).copy()
                        streak[a, r] = 0
            x = g.standard_normal((CHUNK, 10, 1024), dtype="f")
            for u in live.values():
                advance(u, t, x)
            now = t + CHUNK
            if now % STEP == 0:
                q = e.standard_normal((32768, 10))
                keys = list(live)
                pred, y = choices(np.stack([live[k][0] for k in keys]).astype(float), q)
                for k, v in zip(keys, (pred == y).mean(1), strict=True):
                    acc[k[0], k[1], s, now // STEP - 1] = v
                    streak[k] = streak[k] + 1 if v >= 0.75 else 0
                    if streak[k] == 3:
                        clock[k[0], k[1], s] = now - 2 * STEP
                        del live[k]
                if not live and now > max(ages):
                    break
    np.savez_compressed(out / f"fork-{i}.npz", index=i, ages=ages, clock=clock, acc=acc, cpu=process_time() - begin)
    print(i, "cpu", round(process_time() - begin, 1), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
