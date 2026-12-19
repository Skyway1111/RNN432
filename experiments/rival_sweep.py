"""Recalculate the closing-rivals comparisons from the archived predictions, counts and clocks.
Finding: research/angles/integration.md
"""

import csv
import hashlib
import io
import sys

import numpy as np

from az import evidence, model, panel
from az.estimators import rivals
from az.field import pack

RUN = "closing-rivals"
CAPS = rivals.CAPS


def panel_weights(group):
    if group < 12:
        b, scale = divmod(group, 2)
        w = pack(model.load(model.NAMES[b])).astype(float)
        key, n = [2410000, b], 192
    elif group < 15:
        with evidence.arrays("paired-ranks", "late_end") as z:
            w = z["w"][:, list(z["arms"]).index("N"), -1].astype(float)
        if group == 12:
            return w
        key, n, scale = [2418000], len(w), group - 13
    else:
        w = panel.terminals()[41]
        key, n, scale = [2418001, 41], 64, group - 15
    noise = [np.random.default_rng([*key, i]).standard_normal(432) for i in range(n)]
    return w + (0.002, 0.004)[scale] * np.stack(noise)


def read(g, verify):
    with (
        evidence.arrays(RUN, f"forecast{g}") as f,
        evidence.arrays(RUN, f"time{g}") as t,
        evidence.arrays(RUN, f"obs{g}") as o,
    ):
        n = int(o["n"])
        assert n == 2**22
        p = o["hits"].sum(1) / n
        np.testing.assert_array_equal(f["W"], o["W"])
        pred, cost = np.moveaxis(f["model"], -1, 0)
        assert np.all((cost[:, :, 0] > 0) & (cost[:, :, 0] <= CAPS))
        if verify:
            for i, w in enumerate(panel_weights(g)[:verify]):
                assert hashlib.sha256(w).hexdigest() == f["W"][i]
                y, work = np.array([rivals.estimate(w, b) for b in CAPS]).T
                np.testing.assert_array_equal(work, cost[i, :, 0])
                np.testing.assert_allclose(y, pred[i, :, 0], rtol=0, atol=1e-7)
        # Round the median paired draw count up to give iid a whole SIMD block.
        clock = t["clock"]
        equiv = np.median(clock[..., 0] * t["rows"][..., 1] / clock[..., 5], axis=2)
        draws = 16 * np.ceil(equiv / 16)
        np.testing.assert_array_equal(draws, t["matched"][:, :, 0, 1])
        v = p * (1 - p) * n / (n - 1)
        mse = (pred - p[:, None, None]) ** 2 - v[:, None, None] / n
        return np.stack(
            [mse[:, :, 0], v[:, None] / (CAPS // model.SAMPLE_OPS), v[:, None] / draws, mse[:, :, 4], mse[:, :, 7]],
            axis=2,
        )


def score(verify=0):
    # Retain the registered simultaneous bounds, including comparisons omitted from this digest.
    bounds = {}
    for table in ("joint", "broader"):
        rows = csv.DictReader(io.StringIO(evidence.blob(RUN, table + ".tsv").decode()), delimiter="\t")
        for r in rows:
            if r["method"] == "sweep" and r["measure"] == "risk":
                key = (table, r["suite"], r["scale"], int(r["level"]), r["relative_to"])
                bounds[key] = float(r["value"]), float(r["hi"])
    data = [read(g, verify) for g in range(17)]
    print("Ratios of reference-corrected mean squared errors. Below 1 favors the sweep.")
    print("Timing includes random number generation and uses the original warm native kernels.")
    print("Points use the same layout. Lattice2 gets twice the arithmetic cap.")
    print("Upper limits are joint 95% over 108 primary or 1662 broader comparisons.")
    print("suite       sigma  cap(M)     dense   warm32   points lattice2  upper dense  upper warm32  family")
    for suite, scale, groups in [
        ("example", ".002", [0]),
        ("bases", ".002", range(0, 12, 2)),
        ("bases", ".004", range(1, 12, 2)),
        ("ordinary", "clean", [12]),
        ("ordinary", ".002", [13]),
        ("ordinary", ".004", [14]),
        ("2160041", ".002", [15]),
        ("2160041", ".004", [16]),
    ]:
        family = "joint" if suite in ("example", "bases") else "broader"
        risk = np.concatenate([data[g] for g in groups]).mean(0)
        for k, row in enumerate(risk):
            ratios = row[0] / row[1:]
            limits = []
            for name, value in zip(("dense", "warm32"), ratios):
                expected, high = bounds[family, suite, scale, k, name]
                np.testing.assert_allclose(value, expected, rtol=1e-8)
                limits.append(high)
            print(
                f"{suite:<11} {scale:>5} {CAPS[k] / 1e6:7.1f}",
                *(f"{r:8.4f}" for r in ratios),
                *(f"{hi:12.4f}" for hi in limits),
                " ",
                family,
            )


if __name__ == "__main__":
    score(192 if "--verify-all" in sys.argv else int("--verify" in sys.argv))
