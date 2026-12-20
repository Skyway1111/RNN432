"""Two initializations get the same candidates. Transfer the selected training set between them."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from az.learner import advance, initial
from experiments.lessons.choose import RULES, chosen, select

ROOT = 5620000
CHUNK, STEP = 128, 512
LESSON, END = 8192, 24576
POLICIES = (
    "iid",
    "easy",
    "-easy",
    "margin",
    "correct",
    "confident",
    "gap",
    "-upper",
    "other",
    "rejected",
)


def save(path, **fields):
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as f:
        np.savez_compressed(f, **fields)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()


def starts(i):
    if not 0 <= i < 200:
        raise ValueError(i)
    return np.stack([initial(ROOT + i + j) for j in (0, 200)])


def stream(i, lesson=LESSON, end=END):
    pairs = np.random.default_rng(ROOT + 1000 + i)
    tail = np.random.default_rng(ROOT + 3000 + i)
    for t in range(0, end, CHUNK):
        if t < lesson:
            yield pairs.standard_normal((CHUNK, 2, 10, 1024), dtype="f")
        else:
            yield tail.standard_normal((CHUNK, 10, 1024), dtype="f")


def elapsed():
    return np.array([process_time(), perf_counter()])


def train(i, rules=POLICIES, small=False, *, initial_weights=None):
    lesson, end = (STEP, 2 * STEP) if small else (LESSON, END)
    a = elapsed()
    w = np.repeat(starts(i)[None], len(rules), axis=0)
    if initial_weights is not None:
        init = np.asarray(initial_weights, dtype="f")
        if init.shape != (432,) or not np.isfinite(init).all():
            raise ValueError("expected 432 finite initial weights")
        w[:, 0, 0] = init
    members = 2 if initial_weights is None else 1
    select(w[0, 0], 0, np.empty((0, 2, 10, 1024), "f"), "easy")
    advance(w[0, 0], 0, np.empty((0, 10, 1024), "f"))
    setup = elapsed() - a
    gen = stream(i, lesson, end)
    cost = np.zeros((end // CHUNK, len(rules), 2, 2))
    draw = np.empty((len(cost), 2))
    bits = np.zeros((len(rules), 2, lesson, 128), np.uint8)
    checkpoints = []
    for k in range(len(cost)):
        t = k * CHUNK
        a = elapsed()
        x = next(gen)
        draw[k] = elapsed() - a
        for j, name in enumerate(rules):
            # For a single requested start the donor only supplies its easy choices.
            donor = t < lesson and name == "easy" and "other" in rules
            for r, u in enumerate(w[j, : 2 if donor else members]):
                a = elapsed()
                if t >= lesson:
                    advance(u, t, x)
                elif name == "iid":
                    advance(u, t, x[:, 0].copy())
                else:
                    if name in ("other", "rejected"):
                        src = rules.index("easy")
                        if src >= j:
                            raise ValueError("run the source policy first")
                        who = 1 - r if name == "other" else r
                        mask = np.unpackbits(bits[src, who, t : t + CHUNK], axis=-1)
                        if name == "rejected":
                            mask ^= 1
                        advance(u, t, chosen(x, mask))
                    else:
                        mask = select(u, t, x, name)
                    bits[j, r, t : t + CHUNK] = np.packbits(mask, axis=-1)
                cost[k, j, r] = elapsed() - a
        if (t + CHUNK) % STEP == 0:
            if not np.isfinite(w).all():
                raise ArithmeticError(f"nonfinite state at {t + CHUNK}")
            checkpoints.append(w[:, :members].copy())
    return {
        "index": i,
        "rules": rules,
        "states": np.stack(checkpoints, axis=2),
        "bits": bits[:, :members],
        "setup": setup,
        "draw": draw,
        "cost": cost[:, :, :members],
    }


def batches(i, bits, end=END, *, permutation=False):
    """Stream a fixed training set using only the selection bits and the data key."""
    if bits.ndim != 2 or bits.shape[1] != 128 or len(bits) % CHUNK or end % CHUNK:
        raise ValueError("expected a whole number of chunks with one bit per pair")
    for k, x in enumerate(stream(i, len(bits), end)):
        t = k * CHUNK
        if t < len(bits):
            yield chosen(x, np.unpackbits(bits[t : t + CHUNK], axis=-1))
        elif permutation and t < 2 * len(bits):
            if t == len(bits):
                pairs = stream(i, len(bits), end)
            j = t - len(bits)
            yield chosen(next(pairs), np.unpackbits(~bits[j : j + CHUNK], axis=-1))
        else:
            yield x


def replay(data, names, full=True):
    """Verify each selected batch update without consulting the selecting model."""
    i = int(data["index"])
    bits, states = data["bits"], data["states"]
    stop = states.shape[2] * STEP if full else bits.shape[2]
    init = starts(i)
    out = []
    for name in names:
        j = list(data["rules"]).index(name)
        a = elapsed()
        u = init.copy()
        for r in range(2):
            for k, x in enumerate(batches(i, bits[j, r], stop)):
                t = k * CHUNK
                advance(u[r], t, x)
                if (t + CHUNK) % STEP == 0:
                    np.testing.assert_array_equal(u[r], states[j, r, t // STEP])
        out.append(elapsed() - a)
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", nargs="*", type=int)
    p.add_argument(
        "--rules",
        type=lambda s: s.split(","),
        default=POLICIES,
        help="comma-separated rule names",
    )
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and not a.indices:
        p.error("give at least one data index")
    allowed = {*RULES, *("-" + u for u in RULES), "other", "rejected", "iid"}
    if set(a.rules) - allowed or len(set(a.rules)) != len(a.rules):
        p.error("unknown or repeated rule")
    if a.check:
        data = train(14, a.rules, small=True)
        print(
            "Two starts, all rules and all state coordinates replayed",
            replay(data, a.rules)[:, 0].sum(),
        )
        return
    a.root.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        path = a.root / f"train-{i}.npz"
        if path.exists() or path.with_suffix(".part").exists():
            raise FileExistsError(path)
        start = elapsed()
        data = train(i, a.rules)
        save(path, **data)
        print(
            i,
            "CPU and elapsed",
            elapsed() - start,
            "draw",
            data["draw"].sum(0),
            flush=True,
        )


if __name__ == "__main__":
    main()
