"""Enumerate the smallest symmetric integer grid for a strict single-minimum change."""
from itertools import islice, permutations

import numpy as np

from az.model import load
from nulls import trace
from state import Head, same, small


def minimum():
    # Ten distinct entries per row, with one changed, require eleven integers in union.
    w, head = load("example"), Head(small())
    cases = permutations(range(-3, 6))
    candidates = []
    while batch := list(islice(cases, 16384)):
        a = np.array(batch)
        x = np.insert(a[a[:, 0] != 0], 2, -4, axis=1)  # first zero would tie every first gate
        y = x.copy()
        y[:, 2] = -5
        (h, g), (k, f) = (trace(w, v) for v in (x, y))
        la, lb = h @ w.Wo.T, k @ w.Wo.T
        target = x.argsort(1)[:, -2]
        flip = (la.argmax(1) == target) ^ (lb.argmax(1) == target)
        keep = flip & ((g > 0) == (f > 0)).all((1, 2))
        for i in np.flatnonzero(keep):
            if same(head.roll(x[i:i+1, :3]), head.roll(y[i:i+1, :3]))[0]:
                gap = min(np.diff(np.sort(v[i])[-2:])[0] for v in (la, lb))
                candidates.append((gap, x[i].tolist()))
    print(f"EXPLORATORY integer grid: 9! permutations, 8! first zeros excluded,"
          f" {len(candidates)} matched flips. Maximize smaller winner margin, then certify exactly.")
    return max(candidates)[1]
