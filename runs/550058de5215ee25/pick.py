"""usage: pick.py DIR N   First N starts, in seed order, whose later accuracy moved by over .02 at some displacement up to .003. Prints BASE:SCALE for the smallest."""
import sys
from pathlib import Path

import numpy as np

out = []
for p in sorted(Path(sys.argv[1]).glob("scales-*.npz")):
    y = np.load(p)["acc"].mean(1)
    k = np.flatnonzero(np.abs(y[1:4] - y[0]) > 0.02)
    if len(k):
        out.append(f"{p.stem.split('-')[1]}:{k[0]}")
print(*out[: int(sys.argv[2])], sep="\n")
