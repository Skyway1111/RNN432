"""Test robust pooling against an ordinary pooled regression."""
import numpy as np
from weights import arrays, trajectory


if __name__ == "__main__":
    w0, p, y, sim, n = arrays(False)
    for k in ("U", "F", "Q", "C", "UQ", "UF", "UFC"):
        s = np.mean([sim[t] for t in k], axis=0)
        for strength, cap in ((.01, 100), (.05, 2), (.10, 1.5), (.2, 1)):
            out = np.empty_like(y[:, :, :2])
            for fold in range(4):
                test = np.arange(n) % 4 == fold
                ids = np.r_[np.where(~test)[0], np.where(test)[0]]
                out[test] = trajectory(w0[ids], y[~test], s[ids], strength, cap)
            e = ((out-y[:, :, :2])**2).sum((0, 3))/(y[:, :, :2]**2).sum((0, 3))
            print(k, strength, cap, np.round(e[[2,4,5]].ravel(), 4))
