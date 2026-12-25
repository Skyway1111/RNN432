"""usage: shake.py OUT COPIES START [START ...]
Shake sibling 0 of each start by 4% of its weight length at 4,096, as trait-trial did, and run every copy on future 1."""
import sys

from common import *

if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2])
    for start in map(int, sys.argv[3:]):
        s = grow(start, 0)
        d = np.random.default_rng([5809000, start]).standard_normal((n, 432))
        A = np.repeat(s[None], n, 0)
        A[:, 0] += (0.04 * np.linalg.norm(s[0]) / 432**0.5 * d).astype("f")
        acc, _ = future(A, start, 1)
        np.savez(f"{out}/shake-{start}.npz", acc=acc)
        print(start, "shaken", flush=True)
