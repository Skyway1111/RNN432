"""Delayed graft of only the term inherited from the release (stock gradients until graft)."""
from copy import deepcopy
from functools import lru_cache
import sys

import numpy as np
from scipy.special import log_softmax

from az import teachers, zoo
from base import RELEASE, batch, install, pack, read, restore, rng, stream_seed, write
from geometry import unpack
from train import gifts

DELAYS = (0,4,16,64,256)
NAMES = ("ongoing","echo","reflection","moment","weights")
KEYS = ("change","kl","ceZ","accZ","true","same","sameErr","trueErr","weight2","dot","ongoing2")


def insert(z, current, delta, t, k):
    original = z[k].astype(float)
    leftover = (.9 if k==1 else .999)**t*delta[k]
    echo = z.copy()
    echo[k] = original+leftover
    assert np.all(echo[2]>=0)
    sham = z.copy()
    if k == 1:
        sham[k] = original-leftover
    else:
        sham[k] = np.divide(original**2, original+leftover, out=original.copy(),
                            where=original+leftover>0)
    moment = z.copy()
    moment[k] = current[k]
    weights = z.copy()
    weights[0] = current[0]
    return [echo,sham,moment,weights]


def run(seed, cut, masks):
    z, f = gifts(cut,masks)
    delta = f.astype(float)-z
    base = restore(seed,z,RELEASE)
    stream = rng(stream_seed(seed,15000))
    native = [base]
    for k in (1,2):
        child = deepcopy(base)
        edited = z.copy()
        edited[k] = f[k]
        install(child,edited)
        native.append(child)
    ends, starts = [], []
    for t in range(260):
        if t in DELAYS:
            active = []
            states = np.stack([pack(m) for m in native])
            starts.append(states)
            for k in (1,2):
                group = [native[k]]
                for data in insert(states[0],states[k],delta,t,k):
                    model = deepcopy(base)
                    install(model,data)
                    group.append(model)
                active.append(group)
        x,y = batch(stream)
        for net in native:
            zoo.update(net,x,y["Z"])
        if active:
            for group in active:
                for model in group[1:]:
                    zoo.update(model,x,y["Z"])
            if t-3 in DELAYS:
                ends.append(np.stack([pack(base)[0]]+[pack(v)[0] for group in active for v in group]))
                active = []
    archive = np.stack(ends)
    for i in (1,6):
        np.testing.assert_array_equal(archive[0,i],archive[0,i+1])
        np.testing.assert_array_equal(archive[0,i],archive[0,i+3])
        np.testing.assert_array_equal(archive[0,0],archive[0,i+4])
    return dict(starts=np.array(starts),ends=archive)


@lru_cache
def panel():
    x = np.vstack([np.random.default_rng(s).normal(size=(4096,10)) for s in (1856000,1856001)])
    return x,teachers.labels(x)["Z"]


def logits(w):
    a,r,o = unpack(w.astype(float))
    x = panel()[0]
    h = np.zeros((len(x),16))
    for s in x.T:
        h = np.maximum(h @ r.T+s[:,None]*a, 0)
    return h @ o.T


def scores(data):
    _,z = panel()
    rows = np.arange(len(z))
    result = np.zeros((len(DELAYS),2,len(NAMES),len(KEYS)))
    decomposition = np.zeros((len(DELAYS),2,4))
    for j,t in enumerate(DELAYS):
        states = data["starts"].astype(float)
        baseline,*edits = data["ends"][j].astype(float)
        u0 = logits(baseline)
        lp = log_softmax(u0,axis=1)
        p = np.exp(lp)
        initial = u0.argmax(1)
        for i,k in enumerate((1,2)):
            delta = states[0,k,k]-states[0,0,k]
            actual = states[j,k,k]-states[j,0,k]
            direct = (.9 if k==1 else .999)**t*delta
            decomposition[j,i] = delta@delta, actual@actual, direct@direct, actual@direct
            group = edits[5*i:5*(i+1)]
            truth = logits(group[0]).argmax(1)
            changed = truth!=initial
            wrong = changed & (truth!=z)
            d = group[0]-baseline
            for a,v in enumerate(group):
                u = logits(v)
                ans = u.argmax(1)
                logratio = lp-log_softmax(u,axis=1)
                diff = v-baseline
                result[j,i,a] = [(ans!=initial).mean(),(p*logratio).sum()/len(z),logratio[rows,z].mean(),
                                 (ans==z).mean()-(initial==z).mean(),changed.mean(),(changed & (ans==truth)).mean(),
                                 (wrong & (ans==truth)).mean(),wrong.mean(),diff@diff,diff@d,d@d]
    return dict(result=result,decomposition=decomposition)


if __name__ == "__main__":
    job = sys.argv[1]
    for seed in range(*map(int, sys.argv[2:])):
        if job == "trial":
            write("echo",seed,**run(seed,read("cut",seed),read("mask",seed)))
        elif job == "score":
            write("echoScore",seed,**scores(read("echo",seed)))
        else:
            raise ValueError(job)
