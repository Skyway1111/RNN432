"""Forecast the full edited decision before H and L are drawn. Hold the finite-pulse choice fixed."""
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from cases import CUTS, TEST, base, ci, models, portion, quartets
from edits import avg, joint, mean
from forecast import pulse_table, truncated
from run import cost


def predict(m, c):
    r = np.arange(len(c.w))
    _, table = pulse_table(m,c.k)
    i = ((m.wo[c.a]-m.wo[c.b]) * (table[c.a]-table[c.b])).argmax(1)
    prefix = c.x[:,0,:,:-1]
    b = m.forward(prefix) @ m.wh.T
    a, s = prefix[r,0,c.a][:,None,None], prefix[r,0,c.b][:,None,None]
    def decisions(h):
        u = (h[r,0,0,i] - h[r,0,1,i] - h[r,1,0,i] + h[r,1,1,i])/4
        def edited(clamp):
            g = h.copy()
            for t,branch in enumerate((1,-1)):
                change = (branch + clamp*np.sign(m.wi[i])) * u
                g[r,t,0,i] -= change
                g[r,t,1,i] += change
            if clamp:
                assert np.min(g) >= -1e-10
            return (g @ m.wo.T).argmax(-1)
        return (h @ m.wo.T).argmax(-1), edited(0), edited(1)
    def tokens(x,y):
        return decisions(np.stack([np.maximum(0,b + v*m.wi) for v in (x,y)],1))
    def tail_mean(x):
        return np.exp(-x*x/2) / (np.sqrt(2*np.pi)*ndtr(-x))
    preds = dict(expected=decisions(np.stack([truncated(b,m.wi,a,True),
                                              truncated(b,m.wi,s,False)],1)),
                 mean=tokens(tail_mean(a), -tail_mean(-s)),
                 median=tokens(-ndtri(ndtr(-a)/2), ndtri(ndtr(s)/2)))
    truth = decisions(m.forward(c.x))
    out = {}
    for j,key in enumerate(("pure","clamp"),1):
        y, flip = truth[j], truth[0]!=truth[j]
        loss = joint(truth[0]==c.y)-joint(y==c.y)
        stats = dict(flip=avg(flip), no_edit=avg(y==truth[0]), task=avg(y==c.y), zeroJ=loss==0)
        for method, pred in preds.items():
            acc = y==pred[j]
            stats[method] = avg(acc)
            stats[method+"_flip"] = avg(acc & flip)
            stats[method+"_J"] = (joint(pred[0]==c.y)-joint(pred[j]==c.y)) == loss
        out[key] = stats
    return out


if __name__ == "__main__":
    for n,k in CUTS[:2]:
        smoke = "--smoke" in sys.argv
        size,seed = (1024,470999) if smoke else (TEST,base(n,k)+90000)
        c = quartets(n,k,size,seed)
        print(f"\nEdited winner predictions n={n} k={k} seed={seed} N={size}, finite pulse policy")
        data = []
        for label,m in models(n):
            data.append(predict(m,c))
            for key,d in data[-1].items():
                print(label,key,*[f"{j}={mean(d[j],c.w):.5f}" for j in
                                  ("flip","task","expected","mean","median","zeroJ","expected_J")])
        for key in ("pure","clamp"):
            d = {name:np.mean([model[key][name] for model in data],0) for name in data[0][key]}
            print(key,"predict post by unchanged, task, J by zero",*(ci(d[t],c.w) for t in ("no_edit","task","zeroJ")))
            for method in ("expected","mean","median"):
                print(" ",method,"post",ci(d[method],c.w),"vs expected",ci(d[method]-d["expected"],c.w),
                      "on actual flips",portion(d[method+"_flip"],d["flip"],c.w),
                      "signed J change",ci(d[method+"_J"],c.w))
        cost("decisions")
