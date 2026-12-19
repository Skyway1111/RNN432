"""Account for realized errors and edit each missing term in actual learning."""

import numpy as np

from base import CUT, POST, T, TIMES, read
from flow import Point, batches, inverse, step
from score import Scores, counts
from trial import scaled

ERROR = ("sample", "drift", "finite", "smooth", "gate", "adam", "output")
REPLACE = ("H", "scalar", "batch", "drift", "prob", "smooth", "gate", "onlyGate", "length")


def account(i, cut, pred, truth, score):
    """Response to every observed innovation separately, including their signed covariance."""
    w = truth["w"]
    h, r = pred["h"], pred["hyp"]
    p = inverse(cut["A"][2], CUT)
    out = np.zeros((2,2,len(ERROR),T+1))
    ef = np.zeros((2,2,5,T))
    de = np.zeros((2,2,6,432))
    dm = de.copy()
    moments = np.tile(cut["A"][1:], (2,3,1,1))
    for t,(x,y) in enumerate(batches(i, 2, T)):
        eta = POST[t]
        age = CUT+t+1
        a0 = Point(cut["A"][0],x)
        for u in (0,1):
            a = Point(w[u,0,t], x)
            ga = a.back(a.p-y[u])
            state = np.vstack([w[u,0,t],moments[u,0]])
            after = step(state, ga, t)
            np.testing.assert_array_equal(after[0],w[u,0,t+1])
            moments[u,0] = after[1:]
            pa = inverse(after[2],age)
            for v in (0,1):
                wb = w[u,1+v,t]
                b = Point(wb,x)
                d = wb-w[u,0,t]
                h0 = h @ d
                hs = a0.ggn(d)
                hd = a.ggn(d)
                prob = a.back(b.p-a.p)
                g = b.back(b.p-y[v])
                gstar = b.back(b.p-y[v], a.open)
                base = a.back(a.p-y[v])
                shock = np.stack([hs-h0,hd-hs,prob-hd,gstar-base-prob,g-gstar])
                np.testing.assert_allclose(shock.sum(0),g-base-h0,atol=3e-14)
                ef[u,v,:,t] = np.sum(p*shock**2,1)
                state = np.vstack([wb,moments[u,1+v]])
                updated = step(state,g if u==v else g-a.back(y[u]-y[v]),t)
                np.testing.assert_array_equal(updated[0], w[u,1+v,t+1])
                moments[u,1+v] = updated[1:]
                pb = inverse(updated[2],age)
                du = (pb-p)*updated[1]-(pa-p)*after[1]
                dm[u,v] = .9*dm[u,v]+.1*(de[u,v] @ h)
                dm[u,v,:5] += .1*shock
                move = dm[u,v]*p
                move[-1] += du
                de[u,v] = (1-.001*eta)*de[u,v]-eta*move/(1-.9**age)
                out[u,v,:6,t+1] = de[u,v] @ r
                out[u,v,6,t+1] = score["L"][u,v,t+1]-(updated[0]-after[0]) @ r
    error = score["L"]-pred["L"][0]
    closure = np.max(abs(error-out.sum(2)))
    assert closure < 1e-9, closure
    return dict(parts=out, closure=closure, shock=ef)


def edits(i, cut, pred, truth, evaluator):
    """Replace only B's differential gradient. The base path, batches and clock are fixed."""
    w, h = truth["w"], pred["h"]
    p = inverse(cut["A"][2],CUT)
    states = np.tile(cut["B"], (2,len(REPLACE),1,1))
    history = [states[:,:,0].copy()]
    cost = []
    for t,(x,y) in enumerate(batches(i,2,T)):
        root = Point(cut["A"][0],x)
        sizes = []
        for u in (0,1):
            a = Point(w[u,0,t],x)
            ga = a.back(a.p-y[u])
            row = []
            for j,name in enumerate(REPLACE):
                before = states[u,j]
                d = before[0]-w[u,0,t]
                if name == "H":
                    diff = h @ d
                elif name == "scalar":
                    diff = (h @ d)*pred["scales"][2+u]
                elif name == "batch":
                    diff = root.ggn(d)
                elif name == "drift":
                    diff = a.ggn(d)
                else:
                    b = Point(before[0],x)
                    if name == "prob":
                        diff = a.back(b.p-a.p)
                    elif name == "smooth":
                        diff = b.back(b.p-y[u],a.open)-ga
                    elif name == "length":
                        diff = scaled(h @ d,b.back(b.p-y[u])-ga,p)
                    else:
                        gate = b.back(b.p-y[u])-b.back(b.p-y[u],a.open)
                        diff = gate+(a.back(b.p-a.p) if name == "gate" else h @ d)
                updated = step(before,ga+diff,t)
                motion = updated[0]-before[0]
                row.append([(diff*p) @ diff, motion @ motion])
                states[u,j] = updated
            sizes.append(row)
        cost.append(sizes)
        history.append(states[:,:,0].copy())
    hist = np.stack(history,axis=2)
    path = evaluator.L(np.concatenate([w[:,:1,:T+1],hist],axis=1))
    pairs = np.empty((2,len(TIMES),len(REPLACE),4),int)
    for u in (0,1):
        for j,t in enumerate(TIMES):
            a, b = (evaluator.choice(w[u,k,t]) for k in (0,u+1))
            for k in range(len(REPLACE)):
                pairs[u,j,k] = counts(a,b,a,evaluator.choice(hist[u,k,t]))
    return dict(repl=path, replPairs=pairs, replCost=np.stack(cost,axis=2))


def measure(i):
    cut, pred, truth, score = (read(k,i) for k in ("cut","pred","trial","score"))
    evaluator = Scores(cut,2039000 if i<0 else 2030000)
    return dict(**account(i, cut, pred, truth, score), **edits(i, cut, pred, truth, evaluator))
