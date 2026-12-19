"""Equalize actual output displacement at the acute intervention by cross-fitting scalar dose."""
from functools import lru_cache
import sys

import numpy as np
from scipy.special import log_softmax

from az import teachers
from base import read, write
from geometry import unpack

ROWS = ("C","mirror","scramble","S","D","G","U","naturalS","naturalT","naturalB")
COLS = ("scale", "target", "actual", "kl", "change", "eligible", "recover", "errors", "backWrong", "accZ")


@lru_cache
def panel():
    x = np.vstack([np.random.default_rng(seed).normal(size=(4096,10)) for seed in (1857000,1857001)])
    return x, teachers.labels(x)["Z"]


def shift(w):
    a,r,o = unpack(w.astype(float))
    x = panel()[0]
    h = np.zeros((len(x),16))
    for s in x.T:
        h = np.maximum(h @ r.T+s[:,None]*a,0)
    return h @ o.T


def divergence(lp, p, z):
    return (p*(lp-log_softmax(z,axis=1))).sum()/len(z)


def calibrate(u, v, target):
    lp = log_softmax(u,axis=1)
    p = np.exp(lp)
    lo, hi = 0., 1.
    while hi < 4096 and divergence(lp,p,u+hi*v)<target:
        hi *= 2
    for _ in range(16):
        middle = (lo+hi)/2
        if divergence(lp,p,u+middle*v)<target:
            lo = middle
        else:
            hi = middle
    return (lo+hi)/2


def score(cut,mask,pred):
    _, label = panel()
    z = cut["Z"][0].astype(float)
    a = z.copy()
    a[mask["O"]] = cut["N"][0,mask["O"]]
    y = cut["C"][0]-a
    trials = dict(C=a+y,mirror=a-y,scramble=a+pred["flip"][0]*y)
    trials.update({k:cut[k][0] for k in ("S","D","G","U")})
    for name, idx in (("S",mask["S"]),("T",pred["T"]),("B",pred["B"])):
        alt = a.copy()
        alt[idx] += y[idx]
        trials["natural"+name] = alt
    output = {name:shift(w) for name,w in trials.items()}
    original, source = shift(z),shift(a)
    scores = []
    for j in (0,1):
        test = slice(4096*j,4096*(j+1))
        train = slice(4096*(1-j),4096*(2-j))
        l0 = log_softmax(original[test],axis=1)
        p0 = np.exp(l0)
        l1 = log_softmax(source[test],axis=1)
        p1 = np.exp(l1)
        target = divergence(l1,p1,output["C"][test])
        lp = log_softmax(source[train],axis=1)
        goal = divergence(lp,np.exp(lp),output["C"][train])
        old = original[test].argmax(1)
        changed = old!=source[test].argmax(1)
        errors = changed & (old!=label[test])
        part = []
        for name in ROWS:
            diff = output[name]-source
            scale = 1. if name=="C" else calibrate(source[train], diff[train], goal)
            u = source[test]+scale*diff[test]
            answer = u.argmax(1)
            back = answer==old
            part.append([scale,target,divergence(l1,p1,u),divergence(l0,p0,u),(~back).mean(),
                         changed.mean(),(back & changed).mean(),errors.mean(),(back & errors).mean(),
                         (answer==label[test]).mean()-(old==label[test]).mean()])
        scores.append(part)
    return np.array(scores)


if __name__ == "__main__":
    for seed in range(*map(int, sys.argv[1:])):
        write("match",seed,values=score(*(read(k,seed) for k in ("cut","mask","pred"))))
