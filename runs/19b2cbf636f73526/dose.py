"""Independent matched continuation varying graft size and adaptive denominators."""
from copy import deepcopy
from functools import lru_cache
import sys

import numpy as np
from scipy.special import softmax

from az import teachers, zoo
from base import POST, RELEASE, batch, install, pack, read, restore, rng, stream_seed, views, write
from geometry import unpack
from train import gifts

DOSE = ("native", "eighth", "fixed", "fixed_eighth", "population")
METRICS = ("L","alpha","chg","accZ","weight2","align0")


def run(seed, cut, masks):
    z, f = gifts(cut, masks)
    p = 1/(np.sqrt(z[2].astype(float)/(1-.999**RELEASE))+1e-8)
    states = []
    history = []
    net = restore(seed, z, RELEASE)
    for size in (0., 1., .125)*2:
        model = deepcopy(net)
        snapshot = z.copy()
        snapshot[0] = z[0]+size*(f[0].astype(float)-z[0])
        install(model, snapshot)
        states.append(model)
        history.append([snapshot[0]])
    stream = rng(stream_seed(seed,13000))
    for t, eta in enumerate(POST[:16]):
        x,y = batch(stream)
        for i, model in enumerate(states):
            assert model[1].param_groups[0]["lr"] == eta
            zoo.update(model, x, y["Z"])
            if i>=3:
                old = history[i][-1].astype(float)
                m = pack(model)[1].astype(float)
                w = (1-.001*eta)*old-eta*p*m/(1-.9**(RELEASE+t+1))
                for a, b in zip(views(model), np.split(w,[16,272])):
                    a[:] = b
            history[i].append(np.concatenate(views(model)))
    return np.array(history)


@lru_cache
def panel():
    x = np.vstack([np.random.default_rng(s).standard_normal((4096,10)) for s in (1854000,1854001)])
    labels = teachers.labels(x)
    return x, labels["N"], labels["Z"]


def logits(w):
    a,r,o = unpack(w.astype(float))
    x = panel()[0]
    h = np.maximum(x[:,:1]*a, 0)
    for s in x.T[1:]:
        h = np.maximum(h @ r.T+s[:,None]*a, 0)
    return h @ o.T


def score(weights, pred):
    x,n,z = panel()
    rows = np.arange(len(x))
    out = np.empty((5,17,len(METRICS)))
    zero = logits(weights[0,0])
    p = softmax(zero, axis=1)
    project = []
    for i in (1,2):
        u = logits(weights[i,0])-zero
        q = p*(u-(p*u).sum(1,keepdims=True))
        project.append(q/(q*u).sum())
    for t in range(17):
        current = [*weights[:,t], pred["pop_Z"][t], pred["pop_W"][t]]
        values = [logits(w) for w in current]
        for j,(b,w) in enumerate(((0,1),(0,2),(3,4),(3,5),(6,7))):
            u = values[w]-values[b]
            c, d = values[b].argmax(1), values[w].argmax(1)
            delta = current[w].astype(float)-current[b]
            y = weights[1+j%2,0].astype(float)-weights[0,0]
            out[j,t] = [(u*project[j%2]).sum(), (u[rows,n]-u[rows,z]).mean(), (d!=c).mean(),
                        (d==z).mean()-(c==z).mean(), delta @ delta/(y @ y), delta @ y/(y @ y)]
    np.testing.assert_allclose(out[:,0,0], 1., atol=1e-12)
    return out


if __name__ == "__main__":
    job = sys.argv[1]
    for seed in range(*map(int, sys.argv[2:])):
        if job == "trial":
            w = run(seed,read("cut",seed),read("mask",seed))
            write("dose",seed,weights=w)
        elif job == "score":
            write("doseScore",seed,values=score(read("dose",seed)["weights"],read("pred",seed)))
        else:
            raise ValueError(job)
