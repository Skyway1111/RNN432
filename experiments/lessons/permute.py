"""After the chosen half, teach the other half so every rule uses exactly the same pool."""

import argparse
from pathlib import Path

import numpy as np

from az.learner import advance
from experiments.lessons.measure import measure
from experiments.lessons.train import (
    CHUNK,
    END,
    LESSON,
    STEP,
    chosen,
    elapsed,
    save,
    stream,
)


def remainder(i, lesson=LESSON, end=END):
    for k, x in enumerate(stream(i, lesson, end)):
        if k * CHUNK < lesson or k * CHUNK >= 2 * lesson:
            yield x


def finish(data, check=False):
    i, bits = int(data["index"]), data["bits"]
    lesson = STEP if check else LESSON
    end = 3 * lesson
    states = np.empty((*bits.shape[:2], end // STEP, 3, 432), dtype="f")
    states[:, :, : lesson // STEP] = data["states"][:, :, : lesson // STEP]
    w = states[:, :, lesson // STEP - 1].copy()
    cost = np.empty(((end - lesson) // CHUNK, *w.shape[:2], 2))
    for k, x in enumerate(remainder(i, lesson, end)):
        t = k * CHUNK
        for j, row in enumerate(w):
            for r, z in enumerate(row):
                a = elapsed()
                if t < lesson:
                    mask = np.unpackbits(bits[j, r, t : t + CHUNK], axis=-1)
                    batch = chosen(x, 1 - mask)
                    if check:
                        np.testing.assert_array_equal(chosen(x, mask) + batch, x.sum(1))
                else:
                    batch = x
                advance(z, lesson + t, batch)
                cost[k, j, r] = elapsed() - a
        if (t + CHUNK) % STEP == 0:
            states[:, :, (lesson + t) // STEP] = w
    if not np.isfinite(states).all():
        raise ArithmeticError("nonfinite training state")
    return states, cost


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for i in a.indices:
        dst = a.root / f"permute-{i}.npz"
        if not a.check and (dst.exists() or dst.with_suffix(".part").exists()):
            raise FileExistsError(dst)
        start = elapsed()
        with np.load(a.root / f"train-{i}.npz") as d:
            assert i == int(d["index"])
            states, cost = finish(d, a.check)
            names = d["rules"]
        if not a.check:
            assert states.shape[2] * STEP == END
            metrics = measure(i, states[:, :, :, 0])
            with np.load(a.root / f"score-{i}.npz") as ref:
                np.testing.assert_array_equal(names, ref["rules"])
                for key in ("acc", "top"):
                    np.testing.assert_array_equal(
                        ref[key][..., : LESSON // STEP],
                        metrics[key][..., : LESSON // STEP],
                    )
            save(
                dst,
                index=i,
                rules=names,
                states=states[:, :, LESSON // STEP :],
                cost=cost,
                **metrics,
            )
        print(i, "CPU and elapsed", elapsed() - start, flush=True)


if __name__ == "__main__":
    main()
