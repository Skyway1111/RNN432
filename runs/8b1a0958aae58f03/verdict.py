"""Causal effect of each trait: half the gap in later accuracy between networks pushed up and down."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

z = np.load(sys.argv[1])
age, names = int(z["age"]), list(z["names"])
steps = age + 512 * (np.arange(z["pushed"].shape[-1]) + 1)
late, soon = (steps >= 12288) & (steps <= 16384), steps == age + 512
L, I = z["pushed"][..., late].mean(-1), z["intact"][:, late].mean(-1)
n = len(I)
crit = 2.81  # two-sided 5% over ten traits
half = (L[:, 0] - L[:, 1]) / 2
print(f"{n} networks pushed at {age}. Intact later accuracy {I.mean():.3f}, spread {I.std():.3f}")
print(f"{'pushed up by about one spread':32s} effect on wealth, simultaneous 95%     up - intact  down - intact   score 512 steps on (up - down)/2   trait gap left at {2 * age}, spreads")
if "left" in z.files:
    gaps = z["left"]
else:
    from traits import values

    v = lambda w, name: np.mean([values(w, q)[name] for q in (9001, 9002)], 0)
    gaps = [0 if n == "random" else (v(z["later"][k, 0], n) - v(z["later"][k, 1], n)).mean() / 2 / z["spread"][k] for k, n in enumerate(names)]
    if len(sys.argv) > 2:
        np.savez_compressed(sys.argv[2], names=z["names"], spread=z["spread"], pushed=z["pushed"].astype("f"), intact=z["intact"].astype("f"), age=age, left=gaps)
order = np.argsort(-abs(half.mean(1)))
for k in order:
    h, se = half[k].mean(), half[k].std() / n ** 0.5
    s = (z["pushed"][k, 0][:, soon] - z["pushed"][k, 1][:, soon]).mean() / 2
    left = ""
    if names[k] != "random":
        left = f"{gaps[k]:+.2f}"
    print(f"{names[k]:32s} {h:+.4f} [{h - crit * se:+.4f}, {h + crit * se:+.4f}] {'*' if abs(h) > crit * se else ' '}      {(L[k, 0] - I).mean():+.4f}      {(L[k, 1] - I).mean():+.4f}          {s:+.4f}                      {left}")
