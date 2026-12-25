"""usage: still.py OUT AGE BASE [BASE ...]   From AGE on, reset one group of weights to its value at AGE every 16 updates. Which group's growth do networks need, and which carries their differences?"""
import sys

from common import *

if __name__ == "__main__":
    age = int(sys.argv[2])
    for b in map(int, sys.argv[3:]):
        s = live([fresh(birth(b))], b, 0, age, keep=(age,), checks=())[1][age][0]
        m = np.zeros((5, 432), bool)
        m[1, :16] = True  # all input weights
        m[2, 16 + np.random.default_rng([5828000, b]).choice(416, 16, replace=False)] = True  # as many others
        m[3, 272:] = True  # the readout
        m[4, 16:272] = True  # the recurrent matrix
        U, acc = [s.copy() for _ in m], []
        for t in range(age, END, CHUNK):
            x = np.random.default_rng([5820000, b, t]).standard_normal((CHUNK, 10, 1024), "f")
            for u, q in zip(U, m):
                for h in range(0, CHUNK, 16):
                    advance(u, t + h, x[h : h + 16])
                    u[0, q] = s[0, q]
            if (t + CHUNK) % 512 == 0:
                p, y = choices(np.stack([u[0] for u in U]).astype(float), np.random.default_rng([5821000, b, t + CHUNK]).standard_normal((16384, 10)))
                acc.append((p == y).mean(1))
        np.savez(f"{sys.argv[1]}/still-{age}-{b}.npz", acc=np.array(acc).T)
        print(b, np.array(acc)[-9:].mean(0).round(3), flush=True)
