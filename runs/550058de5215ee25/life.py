"""usage: life.py OUT BASE [BASE ...]   Weights every 256 updates to 16,384 and accuracy every 512, for ordinary starts."""
import sys

from common import *

if __name__ == "__main__":
    ages = range(0, END + 1, 256)
    todo = list(map(int, sys.argv[2:]))
    for b in todo:
        acc, kept = live([fresh(birth(b))], b, keep=ages, checks=range(512, END + 1, 512))
        np.savez(f"{sys.argv[1]}/life-{b}.npz", acc=acc[0], W=np.stack([kept[t][0, 0] for t in ages]))
