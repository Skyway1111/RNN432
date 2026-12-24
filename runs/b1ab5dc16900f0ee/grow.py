"""Growth of a small change at birth, for each altered copy against the intact one on identical data."""
import sys

import numpy as np

z = np.load(sys.argv[1])
d, a = z["dist"], z["ages"]
print("median distance from the intact copy on the same data, by step")
print(f"{'redrawn at birth':26s}" + "".join(f"{t:>9d}" for t in a) + "   growth to 2,048 (middle half of starts)")
for n, v in zip(z["names"][1:], d[1:]):
    r = v[:, 3] / v[:, 0]
    print(f"{n:26s}" + "".join(f"{q:9.3f}" for q in np.median(v, 0)) + f"   x{np.median(r):.1f} [{np.percentile(r, 25):.1f}, {np.percentile(r, 75):.1f}]")
print(f"{'weight length':26s}" + "".join(f"{q:9.3f}" for q in np.median(z["norm"], 0)))
