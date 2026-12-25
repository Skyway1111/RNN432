"""usage: lives.py OUT BLOCK [BLOCK ...]   Ordinary lives, 16 starts to a block on one data stream. Weights at five ages, accuracy every 512 updates."""
import sys

from common import *

AGES = (1024, 2048, 4096, 6144, 8192, 12288)

if __name__ == "__main__":
    for k in map(int, sys.argv[2:]):
        W = [birth(5840000 + 16 * k + i) for i in range(16)]
        acc, kept = live([fresh(w) for w in W], 5900000 + k, keep=AGES, checks=range(512, END + 1, 512), rows=8192)
        np.savez(f"{sys.argv[1]}/lives-{k}.npz", acc=acc.astype("f"), W=np.stack([kept[t][:, 0] for t in AGES], 1))
