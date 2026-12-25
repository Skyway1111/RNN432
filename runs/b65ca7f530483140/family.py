"""usage: family.py OUT SIBLINGS START [START ...]   Grow siblings, then run future 0. Saves states at 4,096, 6,144 and 8,192."""
import sys

from common import *

out, n = sys.argv[1], int(sys.argv[2])
for start in map(int, sys.argv[3:]):
    S = np.stack([grow(start, k) for k in range(n)])
    acc, kept = future(S, start, 0, keep=(6144, 8192, 16384))
    np.savez(f"{out}/family-{start}.npz", acc=acc, s4096=S, s6144=kept[6144], s8192=kept[8192], w16384=kept[16384][:, 0])
    print(start, round(float(late(acc).mean()), 3), round(float(late(acc).std()), 4), flush=True)
