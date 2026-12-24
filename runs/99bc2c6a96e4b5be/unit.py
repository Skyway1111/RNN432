"""Exchange one hidden unit, or only its input weight, between twins where it took opposite sides."""
import sys
from pathlib import Path

import numpy as np

from family import curves
from read import load

UNITS = {59: (9, 12), 98: (2, 11)}


def index(i, whole=True):
    m = np.zeros(432, bool)
    m[i] = True
    if whole:
        R = np.zeros((16, 16), bool)
        R[i], R[:, i] = True, True
        O = np.zeros((10, 16), bool)
        O[:, i] = True
        m[16:272], m[272:] = R.ravel(), O.ravel()
    return m


def main(fam, j, k, out):
    S = load(fam, j)[0].astype("f")
    i, c = UNITS[j]
    g = np.random.default_rng(5746000 + j)
    up = g.permutation(np.where(S[:, 0, i] > 0)[0])[k]
    down = g.permutation(np.where(S[:, 0, i] <= 0)[0])[k]
    arms = [S[up], S[down]]
    for m in (index(i), index(i, False), index(c)):
        for host, donor in ((S[up], S[down]), (S[down], S[up])):
            u = host.copy()
            u[:, m] = donor[:, m]
            arms.append(u)
    np.savez(Path(out) / f"unit-{j}-{k}.npz", acc=curves(arms, j, 2), twins=[up, down])


if __name__ == "__main__":
    for k in sys.argv[4:]:
        main(sys.argv[1], int(sys.argv[2]), int(k), sys.argv[3])
