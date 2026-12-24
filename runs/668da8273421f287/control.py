"""Intact starts through the step-0 pipeline. A null for chimeras means nothing unless this recovers the known share."""
import sys
from pathlib import Path

import numpy as np

from az.learner import initial
from transplant import PARTS, race, swap

for n in map(int, sys.argv[2:]):
    saved = np.load(Path(sys.argv[1]) / f"seed-{n}.npz")
    base = initial(int(saved["seed"]))
    states = [base]
    if n % 32 == 0:
        a, b = initial(5732000 + 10 * n + 1), initial(5732000 + 10 * n + 4)
        share, replace = swap(a, base, "rec"), swap(base, b, "rec")
        r = PARTS["rec"]
        assert (share[0, r] == base[0, r]).all() and (np.delete(replace[0], r) == np.delete(base[0], r)).all()
        assert not (share[0, :16] == base[0, :16]).any() and not (replace[0, r] == base[0, r]).any()
        states += [share, replace]
    c = race(states, 0, [5730000 + n], [5731000 + n])
    if n % 32 == 0:
        assert c[1] == saved["share"][1] and c[2] == saved["replace"][1], n
    np.savez(Path(sys.argv[1]) / f"intact-{n}.npz", clock=c[0])
