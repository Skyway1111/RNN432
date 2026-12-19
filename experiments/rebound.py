"""Does a temporary gradient intervention have a delayed benefit?
Finding: research/findings/readout.md
"""

import sys

import numpy as np

from az import evidence, panel

TOPIC = "feedback-rebound"


def check(weights, values, x):
    pred, y = panel.choices(weights, x)
    np.testing.assert_array_equal(y, np.argpartition(x, -2, axis=1)[:, -2])
    correct = pred == y
    np.testing.assert_array_equal(correct.mean(-1), values[..., 0])
    high, second = x.argmax(1) == 9, y == 9
    for k, mask in enumerate((high, second, ~(high | second)), 1):
        np.testing.assert_array_equal(correct[..., mask].mean(-1), values[..., k])


def report(seed, **effects):
    n = len(next(iter(effects.values())))
    indices = np.random.default_rng(seed).integers(n, size=(20000, n))
    for name, values in effects.items():
        lo, hi = np.quantile(values[indices].mean(1) * 100, [0.025, 0.975])
        print(f"{name:24} {100 * values.mean():+7.3f} [{lo:+7.3f}, {hi:+7.3f}]  {np.sum(values > 0):3}/{n}")


def main(verify):
    print("Paired changes in accuracy, percentage points. Pointwise 95% intervals and positive changes.")
    print("U withholds the final upper comparison for 1024 steps. N trains normally. Times from release.")
    with evidence.arrays(TOPIC, "panels") as observations:
        for age in (4096, 8192, 16384):
            values = observations[str(age)]
            with evidence.arrays(TOPIC, f"raw{age}") as data:
                arms = dict(zip(["onset", *data["names"]], values[:, :, 0].T, strict=True))
                if verify:
                    initial, trained = data["before"][:, 0, 0], data["w"]
                    for i, (w, after) in enumerate(zip(initial, trained, strict=True)):
                        x = np.random.default_rng([2452000 + i, age]).normal(size=(4096, 10))
                        check(np.vstack([w, after]), values[i][:, [0, 2, 3, 4]], x)
            print("Onset", age)
            steps = (0, 256, 1024, 2048, 4096, 8192) + ((16384,) if age == 8192 else ())
            report(2459000, **{f"U - N at {t}": arms[f"U:{t}"] - arms[f"N:{t}"] for t in steps})
            if age == 8192:
                effects = {name: arms[name + ":2048"] for name in ("N", "U", "Uv", "Um", "UvGlobal", "L", "H", "P")}
                print("At +2048, undo part of U's optimizer state at release")
                report(
                    2459000,
                    **{
                        label: effects["U"] - effects[arm]
                        for label, arm in [
                            ("Squared gradients", "Uv"),
                            ("Momentum", "Um"),
                            ("Global scale", "UvGlobal"),
                        ]
                    },
                )
                print("At +2048, simpler interventions relative to N")
                report(
                    2459000,
                    **{
                        label: effects[arm] - effects["N"]
                        for label, arm in [("Step lengths", "L"), ("Signed mean", "H"), ("Threshold", "P")]
                    },
                )

    for study in ("window", "speed"):
        with evidence.arrays(TOPIC, study) as data:
            scores = data["hit"]
            if verify:
                for i, (seed, weights) in enumerate(zip(data["seed"], data["w"], strict=True)):
                    key = [seed, 8192] if study == "window" else [seed, 8192, 1]
                    x = np.random.default_rng(key).normal(size=(8192, 10))
                    check(weights, scores[i], x)
            hit = scores[:, -1, :, 0].T
            print("Fresh recovery at +2048", study)
            if study == "window":
                _, u, _, early, late = hit
                report(2459004, early_cost=u - early, late_cost=u - late, difference=late - early)
            else:
                n, u, _, matched = hit[:4]
                report(2459005, ordinary_recovery=u - n, matched_lengths=matched - n)


if __name__ == "__main__":
    main("--verify" in sys.argv)
