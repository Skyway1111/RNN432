"""Paired effect of each gift, for all networks and by how rich the intact copy became on other data."""
import sys

import numpy as np

z = np.load(sys.argv[1])
START = 4096
steps = START + 512 * (np.arange(z["curves"].shape[2]) + 1)
late = (steps >= 12288) & (steps <= 16384)
L, base, arms = z["curves"][:, :, late].mean(2), z["rank"][:, late].mean(1), list(z["arms"])
n = L.shape[1]
third = np.argsort(np.argsort(base)) * 3 // n
K = np.random.default_rng(5773000).integers(0, n, (4000, n))


def line(name, d):
    m = d[K].mean(1)
    cells = [f"{d.mean():+.4f} [{np.percentile(m, 2.5):+.4f}, {np.percentile(m, 97.5):+.4f}]"]
    for t in range(3):
        v = d[third == t]
        cells.append(f"{v.mean():+.4f} +- {1.96 * v.std() / len(v) ** 0.5:.4f}")
    print(f"{name:34s} {cells[0]:32s}" + "".join(f"{c:>20s}" for c in cells[1:]))


print("intact wealth by third:", [round(float(L[0, third == t].mean()), 3) for t in range(3)], " all", round(float(L[0].mean()), 3))
print(f"{'change in wealth':34s} {'all networks':32s}{'poor third':>20s}{'middle':>20s}{'rich third':>20s}")
for a in range(1, len(arms)):
    line(f"{arms[a]} - intact", L[a] - L[0])
i = {k: a for a, k in enumerate(arms)}
line("referee - cheerleader", L[i["referee"]] - L[i["cheerleader"]])
line("referee - newborn", L[i["referee"]] - L[i["newborn"]])
line("two referees - two cheerleaders", L[i["two referees"]] - L[i["two cheerleaders"]])
print("mean accuracy at", steps[[0, 3, 7, 15, 23]].tolist())
for a, k in enumerate(arms):
    print(f"  {k:18s}", z["curves"][a][:, [0, 3, 7, 15, 23]].mean(0).round(3))
