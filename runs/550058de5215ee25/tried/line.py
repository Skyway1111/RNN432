"""usage: line.py OUT FAMILIES START [START ...]   Walk straight between two siblings at 4,096 and train every point on one future."""
import sys

from common import *

STEPS = np.linspace(0, 1, 17)

if __name__ == "__main__":
    for s in map(int, sys.argv[3:]):
        z = np.load(f"{sys.argv[2]}/family-{s}.npz")
        S = z["s4096"].astype(float)
        for n, (a, b) in enumerate(np.random.default_rng(s + 1).permutation(len(S))[:4].reshape(2, 2)):
            # Second moments are variances, so a straight line keeps them positive.
            P = [((1 - q) * S[a] + q * S[b]).astype("f") for q in STEPS]
            acc, _ = live(P, s, 4096)
            np.savez(f"{sys.argv[1]}/line-{s}-{n}.npz", acc=acc, pair=(a, b))
            print(s, n, acc.mean(1).round(3), flush=True)
