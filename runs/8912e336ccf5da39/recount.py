"""Recompute reference-corrected primary risks via direct indexing."""

import csv
import os
import sys
from pathlib import Path

import numpy as np

r = Path(os.getenv("RUN_OUT", Path(__file__).parent / ".cache/replay"))
batches = 100 if "smoke" in sys.argv else 10000
rng = np.random.default_rng(2072100 if batches == 100 else 2062000)
data = np.load(r / "forecast.npz")
p = np.stack([np.load(r / ("truth%d.npz" % b))["truth"].sum(2) / 1048576 for b in range(6)])
mu = p[..., None]
correct = mu * (1 - mu) / 1048575
raw = (data["y"][..., 0] - mu) ** 2
other = (data["y"][..., 10] - mu) ** 2
variance = 1048576 * correct
actual = variance / (data["ops"][..., 0] // 2880)
cap = variance / np.array([312, 625, 1250, 2500])
z = np.stack([raw - correct, other - correct, actual, cap], -1).transpose(0, 2, 1, 3, 4)
n = p.shape[2]
boot = [z.mean((0, 1))[None]]
for _ in range(batches // 20):
    j = rng.integers(n, size=(20, 6, n), dtype=np.int32)
    boot.append(z[np.arange(6)[None, :, None], j].mean((1, 2)))
a, b, c, d = np.moveaxis(np.concatenate(boot), -1, 0)
qs = []
for t in (a / c, a / d):
    qs.extend([t[0], *np.percentile(t[1:], (2.5, 97.5), axis=0)])
with (r / "metrics.tsv").open() as f:
    rows = [
        row for row in csv.DictReader(f, delimiter="\t") if row["method"] == "gap" and row["group"] == "all"
    ]
truth = np.array(
    [
        [float(row[k]) for k in ("actual", "actual_lo", "actual_hi", "cap", "cap_lo", "cap_hi")]
        for row in rows
    ]
).reshape(2, 4, 6)
obs = np.stack(qs, -1)
print(
    "Direct-index bootstrap check max absolute ratio or interval difference from metrics.tsv",
    abs(obs - truth).max(),
)
np.testing.assert_allclose(obs, truth, atol=1.0e-8, rtol=1.0e-8)
r3 = (a / d).mean(-1) / (b / d).mean(-1)
print("P3 independent ratios", r3[0], "pointwise intervals", np.percentile(r3[1:], (2.5, 97.5), axis=0).T)
print(
    "Primary realized work min/median/max across six groups and both scales",
    np.quantile(data["ops"][..., 0], [0, 0.5, 1], axis=(0, 1, 2)),
)
