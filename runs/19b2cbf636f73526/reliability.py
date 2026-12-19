"""Residuals reproducible across two independently sampled continuations."""
import sys

import numpy as np
from scipy.special import softmax

from base import AT, read, write
from score import TIMES, logits, weighted

ARMS = ("W","M","V","F")
KEYS = ("crossW","sizeW","crossZ","sizeZ","changes","joint","sameNew","both","sameStock")


def score(a,b):
    out = np.empty((len(TIMES),len(ARMS),len(KEYS)))
    prob = softmax(logits(a["Z"][0]),axis=1)
    for j,t in enumerate(TIMES):
        i = AT[t]
        base = [logits(trial["Z"][i]) for trial in (a,b)]
        c0,d0 = [u.argmax(1) for u in base]
        for k,name in enumerate(ARMS):
            shifts = []
            for u,trial in zip(base,(a,b)):
                w = trial[name][i].astype(float)
                z = logits(w)
                shifts.append((w-trial["Z"][i],z-u,z.argmax(1)))
            (w,x,c),(v,y,d) = shifts
            px,py = weighted(prob,x),weighted(prob,y)
            ia,ib = c!=c0,d!=d0
            both = ia & ib
            same = both & (c==d)
            out[j,k] = [w@v,(w@w+v@v)/2,(px*y).sum()/len(x),((px*x).sum()+(py*y).sum())/(2*len(x)),
                        (ia.mean()+ib.mean())/2,both.mean(),same.mean(),(same & (c0==d0)).mean(),
                        (c0==d0).mean()]
    return out


if __name__ == "__main__":
    for seed in range(*map(int,sys.argv[1:])):
        write("cross",seed,values=score(read("trial",seed),read("repeat",seed)))
