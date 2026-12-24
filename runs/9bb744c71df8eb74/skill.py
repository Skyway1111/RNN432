"""Four-case leader revision on archived states. Fresh inputs, no training."""
import sys
from pathlib import Path

import numpy as np

from experiments.quartet import decompose, prefixes

NAMES = ("all_four", "sign", "margin", "interaction", "threshold_pair", "threshold_outsider", "revised")
N = 4096


def measure(theta, data):
    y, scale, _, _, m, _, _ = decompose(theta.astype(float), data)
    w = data[-1]
    d, tp, tb = (y / scale[:, 1:2]).T
    return [w @ m[:, 2], w @ m[:, 0], w @ (d - np.maximum(tp, tb)), w @ d, w @ tp, w @ tb, w @ m[:, 1]]


def main(i, raw, out):
    S = np.load(raw / f"train-{i}.npz")["states"][:, :, :, 0]
    data = prefixes(5722000 + i, N)
    decompose(S[0, 0, 15].astype(float), data, check=True)
    ages = (1, 3, 7, 11, 15)
    ordinary = np.array([[measure(S[0, r, a], data) for a in ages] for r in range(2)])
    release = np.array([[measure(S[p, r, 15], data) for r in range(2)] for p in range(S.shape[0])])
    np.savez(out / f"skill-{i}.npz", ordinary=ordinary, release=release, names=NAMES, steps=[512 * (a + 1) for a in ages])


if __name__ == "__main__":
    for i in sys.argv[3:]:
        main(int(i), Path(sys.argv[1]), Path(sys.argv[2]))
