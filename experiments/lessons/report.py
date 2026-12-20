"""Audit sealed selection and permutation outcomes. Keep paired starts together."""

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.lessons.measure import AGES, SCORES, hit
from experiments.lessons.train import CHUNK, END, LESSON, POLICIES, STEP, save

SCHEDULES = ("selection", "permutation")
PAIRS = list(combinations(range(len(POLICIES)), 2))
CENSOR = END - STEP


def record(root, i):
    def load(stage):
        with np.load(root / f"{stage}-{i}.npz") as z:
            np.testing.assert_array_equal(z["rules"], POLICIES)
            assert z["index"] == i
            return dict(z)

    t, fresh, fixed = (load(stage) for stage in ("train", "score", "permute"))
    bits = t["bits"]
    assert not bits[0].any()
    np.testing.assert_array_equal(
        bits[POLICIES.index("easy"), ::-1], bits[POLICIES.index("other")]
    )
    np.testing.assert_array_equal(
        ~bits[POLICIES.index("easy")], bits[POLICIES.index("rejected")]
    )
    for z in fresh, fixed:
        np.testing.assert_array_equal(z["ages"], AGES)
        np.testing.assert_array_equal(z["scores"], SCORES)
        assert z["rows"] == 32768
        assert z["acc"].shape == (len(POLICIES), 2, 2, END // STEP)
        assert np.isfinite(z["calibration"]).all()
        assert np.all((z["acc"] >= 0) & (z["top"] >= 0) & (z["acc"] + z["top"] <= 1))
    for key in ("acc", "top"):
        np.testing.assert_array_equal(
            fresh[key][..., : LESSON // STEP], fixed[key][..., : LESSON // STEP]
        )
    np.testing.assert_array_equal(
        fresh["calibration"][..., :2, :], fixed["calibration"][..., :2, :]
    )
    cut = LESSON // CHUNK
    cost = np.stack([t["cost"], np.concatenate([t["cost"][:cut], fixed["cost"]])])
    # Sum CPU and wall times over each 512-update interval. Rows indexed as in hit().
    clock = (
        cost.reshape(2, END // STEP, STEP // CHUNK, len(POLICIES), 2, 2)
        .sum(2)
        .transpose(0, 2, 3, 1, 4)
    )
    return {
        **{
            k: np.stack([fresh[k], fixed[k]])
            for k in ("acc", "top", "calibration", "evaluation")
        },
        "clock": clock,
        "setup": t["setup"],
        "draw": t["draw"],
        "hashes": [sha256(x).hexdigest() for x in (bits, t["states"], fixed["states"])],
    }


def collect(root, indices):
    records = [record(root, i) for i in indices]
    return {
        "index": np.array(indices),
        "rules": POLICIES,
        "schedules": SCHEDULES,
        "scores": SCORES,
        "ages": AGES,
        **{k: np.stack([r[k] for r in records]) for k in records[0]},
    }


def bands(values, seed=5629026):
    """One row per independent stream. Return mean and joint two-sided bands by column."""
    n = len(values)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=20000)
    x = values.reshape(n, -1)
    point = x.mean(0)
    boot = counts @ x / n
    se = boot.std(0, ddof=1)
    if (se == 0).any():
        raise ValueError("degenerate stream contrast")
    q = np.quantile((abs(boot - point) / se).max(1), 0.95)
    return np.stack([point, point - q * se, point + q * se], 1).reshape(
        *values.shape[1:], 3
    )


def times(z, target):
    pooled = z["acc"].mean(-2)
    time = hit(pooled, target)
    means = time.mean(-1)
    diff = np.stack([means[:, :, a] - means[:, :, b] for a, b in PAIRS], -1)
    return time, bands(diff)


def calibration(z):
    a = z["calibration"][:, 0].mean(2)
    delta = a[:, POLICIES.index("easy")] - a[:, POLICIES.index("iid")]
    before = delta[:, AGES.index(LESSON)]
    after = delta[:, AGES.index(LESSON + STEP)]
    return bands(
        np.column_stack(
            [
                before[:, 1] - before[:, 0],
                after[:, 1] - after[:, 0],
                before[:, 2],
                before[:, 3] - 0.5 * before[:, 2],
            ]
        )
    )


def compute(z, time):
    """Single-core time through the restricted crossing, including any external lesson."""
    cpu = np.asarray(z["clock"])[..., 0]
    active = np.arange(1, cpu.shape[-1] + 1) * STEP <= time[..., None]
    charge = (cpu * active).sum(-1)
    teacher = cpu[:, :, POLICIES.index("easy"), :, : LESSON // STEP].sum(-1)
    charge[:, :, POLICIES.index("other")] += teacher[:, :, ::-1]
    charge[:, :, POLICIES.index("rejected")] += teacher
    return charge


def report(z):
    print("Data indices", z["index"])
    print("Differences are first minus second in updates, with simultaneous 95% bands.")
    print(
        "CPU includes scoring and required teachers. Input draws and evaluation are separate."
    )
    print("Mean full draw time", z["draw"].sum(1).mean(0), "setup", z["setup"].mean(0))
    for target in (0.75, 0.60, 0.80):
        time, limits = times(z, target)
        panels = hit(z["acc"], target)
        cost = compute(z, time)
        for k, mode in enumerate(SCHEDULES):
            print(
                mode,
                target,
                f"restricted mean / censored / CPU s / panel means / i{z['index'][0]} first member",
            )
            for j, name in enumerate(POLICIES):
                x = time[:, k, j]
                print(
                    f"{name:10}",
                    x.mean(),
                    (x == CENSOR).sum(),
                    round(cost[:, k, j].mean(), 4),
                    panels[:, k, j].mean((0, 1)),
                    x[0, 0],
                )
            for (a, b), bounds in zip(PAIRS, limits[k], strict=True):
                print(POLICIES[a], POLICIES[b], *bounds.round(3))
    print("Easy minus iid, calibration effects")
    for label, interval in zip(
        ("gap 8192", "gap 8704", "loss 8192", "scaled minus half excess 8192"),
        calibration(z),
        strict=True,
    ):
        print(label, *interval.round(6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="raw directory or compact .npz")
    p.add_argument("--save", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    ids = range(6, 10) if args.pilot else range(32, 64)
    if args.path.is_dir():
        data = collect(args.path, ids)
    else:
        with np.load(args.path) as z:
            data = dict(z)
        np.testing.assert_array_equal(data["index"], ids)
        np.testing.assert_array_equal(data["rules"], POLICIES)
    if args.save:
        save(args.save, **data)
    report(data)


if __name__ == "__main__":
    main()
