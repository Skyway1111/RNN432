"""Search or replay actual training sets for one flat RNN432 initialization."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from az.learner import advance

from .measure import hit, measure
from .permute import finish
from .report import CENSOR, SCHEDULES
from .train import CHUNK, LESSON, POLICIES, STEP, batches, elapsed, save, starts, train


def package(i, w0, bits, paths, scores):
    # One digest per trajectory checks all weights and Adam moments every 512 steps.
    hashes = [[sha256(row.tobytes()).hexdigest() for row in path] for path in paths]
    return {
        "index": i,
        "initial": w0,
        "bits": bits,
        "rules": POLICIES,
        "scores": np.stack(scores),
        "hashes": hashes,
    }


def search(i, w0):
    """Run all ten policies on one shared candidate stream. The second start is a teacher."""
    w0 = np.asarray(w0, dtype="f")
    selected = train(i, initial_weights=w0)
    fixed, _ = finish(selected)
    paths = [selected["states"][:, 0], fixed[:, 0]]
    scores = [measure(i, v[:, None, :, 0])["acc"][:, 0] for v in paths]
    return package(i, w0, selected["bits"][:, 0], paths, scores)


def export(root, i):
    """Extract the first start from a completed paired study."""

    def load(stage):
        with np.load(root / f"{stage}-{i}.npz") as z:
            np.testing.assert_array_equal(z["rules"], POLICIES)
            assert z["index"] == i
            return dict(z)

    t, f, s = map(load, ("train", "permute", "score"))
    a = t["states"][:, 0]
    b = np.concatenate([a[:, : LESSON // STEP], f["states"][:, 0]], axis=1)
    return package(
        i, starts(i)[0, 0], t["bits"][:, 0], [a, b], [s["acc"][:, 0], f["acc"][:, 0]]
    )


def ranked(course, target=0.75):
    """First of three consecutive passes. Misses remain separate from the latest success."""
    if not 0 < target <= 1:
        raise ValueError("accuracy target must lie in (0, 1]")
    return [
        sorted(
            (int(t), str(rule)) for t, rule in zip(row, course["rules"], strict=True)
        )
        for row in hit(np.mean(course["scores"], axis=-2), target)
    ]


def replay(course, rule, schedule):
    """Recreate all checkpoints from the initial weights, pair mask and data key alone."""
    j = list(course["rules"]).index(rule)
    k = SCHEDULES.index(schedule)
    data = batches(int(course["index"]), course["bits"][j], permutation=k == 1)
    state = np.zeros((3, 432), np.float32)
    state[0] = course["initial"]
    path = []
    for step, x in enumerate(data):
        t = step * CHUNK
        advance(state, t, x)
        if (t + CHUNK) % STEP == 0:
            path.append(state.copy())
    path = np.stack(path)
    if sha256(path.tobytes()).hexdigest() != course["hashes"][k][j]:
        raise ValueError("checkpoint mismatch, check the CPU build and the data stream")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    gen = p.add_mutually_exclusive_group()
    gen.add_argument("--weights", type=Path, help="search from a new flat .npy")
    gen.add_argument(
        "--from-study", type=Path, help="export from a completed study directory"
    )
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--target", type=float, default=0.75)
    p.add_argument(
        "--verify",
        action="store_true",
        help="replay the fastest and latest successful courses",
    )
    a = p.parse_args()
    if not 0 < a.target <= 1:
        p.error("target must lie in (0, 1]")
    if a.weights or a.from_study:
        if a.bundle.exists() or a.bundle.with_suffix(".part").exists():
            p.error("choose an unused output path")
        start = elapsed()
        z = (
            search(a.index, np.load(a.weights))
            if a.weights
            else export(a.from_study, a.index)
        )
        print(
            "search" if a.weights else "export",
            "CPU and elapsed seconds",
            elapsed() - start,
        )
        save(a.bundle, **z)
    with np.load(a.bundle) as f:
        z = dict(f)
    for k, row in enumerate(ranked(z, a.target)):
        schedule = SCHEDULES[k]
        print(schedule, *[f"{r}={t if t < CENSOR else 'miss'}" for t, r in row])
        success = [pair for pair in row if pair[0] < CENSOR]
        if a.verify and success:
            for rule in dict.fromkeys((success[0][1], success[-1][1])):
                start = elapsed()
                path = replay(z, rule, schedule)
                cost = elapsed() - start
                scores = measure(int(z["index"]), path[None, None, :, 0])["acc"][0, 0]
                np.testing.assert_array_equal(
                    scores, z["scores"][k, list(z["rules"]).index(rule)]
                )
                print("verified", rule, "replay CPU and elapsed seconds", cost)


if __name__ == "__main__":
    main()
