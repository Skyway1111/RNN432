"""Posthoc timing of K. Switch the virtual optimizer, preserving both moments."""
import sys
import numpy as np

from adjust import advance
from behavior import forward, get, panel
from design import batches, grid
from paths import BIN, ROOT, TMP, budget
from weights import load


def main(check):
    n = 1 if check else 80
    x = panel("eval")
    tr = [load("test", k)[:n,7,0].astype(float) for k in (1,2)]
    choices = [get(f"test{k}", "eval")[:n,2].argmax(-1) for k in (1,2)]
    sample = batches("Q", grid("Q",4096*256), 4096)
    u = load("test", "Q")
    z = np.load(TMP/"adjust-K.npz")["state"]
    ans = {}
    for first, snapshots in (("Q",u[:n,1]),("K",z[:n,0])):
        for second, mode in (("Q",0),("K",1)):
            label = first + second
            if first == second and not check:
                continue
            states = snapshots.copy()
            for i,s in enumerate(states):
                for j in range(2,8):
                    advance(s,j*BIN,sample[j],mode)
            if first == second:
                np.testing.assert_array_equal(states, u[:n,7] if mode==0 else z[:n,2])
            w = states[:,0].astype(float)
            c = np.stack([forward(v,x).astype("f4").argmax(-1) for v in w])
            err = np.mean([np.square(w-a).sum(-1) for a in tr],0)
            match = np.mean([(c==a).mean(-1) for a in choices],0)
            ans[label] = np.stack([err,match],1)
            print(label, n, ans[label].mean(0), budget())
    if not check:
        np.savez_compressed(ROOT/"crossover.npz", **ans)


if __name__=="__main__":
    main(sys.argv[1]=="check")
