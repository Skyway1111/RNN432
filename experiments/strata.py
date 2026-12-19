"""Recompute the shared-prefix estimator comparisons from sealed predictions and paired timings.
Finding: research/angles/strata.md
"""

import csv
import io
import sys

import numpy as np

from az import evidence, model, panel
from az.estimators import strata

TOPIC = "centerline-transfer"
GROUPS = ("terminal", "terminal_N", "early_N")
SCALES = (0.002, 0.004)


def weights(g):
    if g == 0:
        return panel.terminals()
    with evidence.arrays("paired-ranks", "late_end" if g == 1 else "main_end") as z:
        assert z["arms"][0] == "N"
        return (z["w"][:, 0, -1] if g == 1 else z["w"][192:, 0]).astype(float)


def replay(g, bases, cap, pred, charge):
    for b, w in enumerate(bases):
        noise = np.random.default_rng([2430100 + g, b]).standard_normal((pred.shape[2], 432))
        for s, sigma in enumerate(SCALES):
            for j, rule in enumerate(("switch", "mass", "uniform")):
                y, work = np.array([strata.estimate(x, cap, rule=rule) for x in w + sigma * noise]).T
                np.testing.assert_array_equal(work, charge)
                np.testing.assert_allclose(y, pred[b, s, :, j], rtol=0, atol=1e-7)


def counts(g, level):
    """Match fresh and prelabelled float32 to the original kernel. Give iid the faster core."""
    draws = np.zeros((2, 2), dtype=int)
    for core in range(2):
        with evidence.arrays(TOPIC, f"raw/clock{g}_{level}_{core}") as z:
            for s in range(2):
                key = f"{s}0"
                size = z["size" + key][1:]
                for phase in ("raw", "mid", "ns"):
                    ns = z[phase + key]
                    ratio = np.median(ns[..., :1] / ns[..., 5:12], axis=(0, 1))
                    best = np.array([ratio[:4].max(), ratio[4:].max()])
                    fitted = 16 * np.ceil(best * size / 16).astype(int)
                    size = np.maximum(size, fitted) if phase == "ns" else fitted
                np.testing.assert_array_equal(size, z["paid" + key][1:])
                draws[s] = np.maximum(draws[s], size)
    return draws


def score(verify=0):
    table = io.StringIO(evidence.blob(TOPIC, "tables/new_bands.tsv").decode())
    bounds = {
        (r["group"], int(r["level"]), int(r["arm"]), r["family"]): np.array(
            [float(r[k]) for k in ("estimate", "low", "high")]
        )
        for r in csv.DictReader(table, delimiter="\t")
    }
    print("Exploratory. MSE corrected for reference noise using 2^20 independent decisions per copy.")
    print("First four columns of ratios use dense iid at the arithmetic cap. Lower is better.")
    print("Fresh and bank use ideal iid risk at matched warm float32 counts. Original cached layout.")
    print("Upper bounds are joint 95% per cohort and rival. Delta is (switch - mass) / dense risk.")
    print(
        "cohort      sigma cap(M)  charge  switch    mass uniform    live   fresh   upper    bank   upper   delta     joint 95%"
    )
    for g, group in enumerate(GROUPS):
        bases = weights(g)[:verify] if verify else None
        with evidence.arrays(TOPIC, f"raw/newtruth{g}") as z:
            n = 2 * int(z["half"])
            assert n == 2**20
            p = z["halves"].sum(-1) / n
            v = p * (1 - p) * n / (n - 1)
        for cap in strata.CAPS:
            level = cap // strata.CAPS[0]
            with evidence.arrays(TOPIC, f"raw/new{g}_{level}") as z:
                pred = z["y"][..., [0, 1, 2, 6]]
                work = int(z["spent"])
                assert 0 < work <= cap
                if verify:
                    replay(g, bases, cap, pred, work)
            mse = ((pred - p[..., None]) ** 2 - v[..., None] / n).mean((0, 2))
            var = v.mean((0, 2))[:, None]
            ratios = mse / (var / (cap // model.SAMPLE_OPS))
            timed = mse[:, :1] * counts(g, level) / var
            for s, sigma in enumerate(SCALES):
                switch, mass, uniform, live = ratios[s]
                fresh, bank = timed[s]
                key = group, level, round(sigma * 1000)
                checks = {
                    "switch_dense": switch,
                    "mass_dense": mass,
                    "switch_minus_uniform": switch - uniform,
                    "switch_minus_live": switch - live,
                    "switch_fresh32": fresh,
                    "switch_cached32": bank,
                    "switch_minus_mass": switch - mass,
                }
                for name, value in checks.items():
                    np.testing.assert_allclose(bounds[*key, name][0], value, rtol=0, atol=1e-9)
                uf = bounds[*key, "switch_fresh32"][2]
                ub = bounds[*key, "switch_cached32"][2]
                _, lo, hi = bounds[*key, "switch_minus_mass"]
                print(
                    f"{group:<11} {sigma:.3f} {cap / 1e6:6.1f} {work:7d}",
                    *(f"{r:7.4f}" for r in (*ratios[s], fresh, uf, bank, ub, switch - mass)),
                    f"[{lo:7.4f},{hi:7.4f}]",
                )


if __name__ == "__main__":
    score(320 if "--verify-all" in sys.argv else int("--verify" in sys.argv))
