"""Train with only selected terms of the differential label contrast."""

import numpy as np

from base import CUT, T, TIMES, read
from flow import Point, batches, inverse, step
from score import Scores, counts
from surface import final, inject, select
from trial import scaled

SITES = ("last", "pair", "unit", "omit", "count", "blind", "early", "unitNorm",
         "bottom", "top", "bottom4", "integral", "lastUnit", "other")


def design(i):
    return select(i, read("cut", i), read("pred",i))


def masks(s):
    final_all = np.zeros((10,16))
    final_all[9] = 1
    pair = final_all.copy()
    pair[8] = 1
    eye = np.eye(16)
    unit = eye[int(s["j"])]
    return dict(last=final_all, pair=pair, unit=pair*unit, omit=pair*unit,
                count=pair*eye[s["count"].argmax()], blind=pair*eye[s["blind"].argmax()],
                early=np.roll(pair,-2,axis=0)*unit, unitNorm=pair*unit,
                bottom=final_all, top=final_all, bottom4=final_all, lastUnit=final_all*unit,
                other=1.-pair)


def test(i, stream=2):
    cut, truth, s = (read(k,i) for k in ("cut","trial" if stream==2 else "repeat","sites"))
    w = truth["w"]
    chosen = masks(s)
    p = inverse(cut["A"][2],CUT)
    states = np.tile(cut["B"], (2,len(SITES),1,1))
    history = [states[:,:,0].copy()]
    costs = []
    for t,(x,y) in enumerate(batches(i,stream,T)):
        rank = (x[:,:9]>x[:,9:]).sum(1)+1
        rows = dict(bottom=rank>4, top=rank<=4, bottom4=rank>6)
        current = []
        for u in (0,1):
            a = Point(w[u,0,t],x)
            label = y[u]-y[1-u]
            ua = a.back(label)
            sizes = []
            for j,name in enumerate(SITES):
                state = states[u,j]
                b = Point(state[0],x)
                edit = ((1-2*u)*final(a,b) if name=="integral"
                        else inject(a,b,label,chosen[name],rows.get(name)))
                if name=="omit":
                    edit = b.back(label)-ua-edit
                if name=="unitNorm":
                    edit = scaled(edit,b.back(label)-ua,p)
                new = step(state,b.back(b.p-y[u])+edit,t)
                d = new[0]-state[0]
                sizes.append([(edit*p) @ edit, edit @ edit, d @ d])
                states[u,j] = new
            current.append(sizes)
        history.append(states[:,:,0].copy())
        costs.append(current)
    hist = np.stack(history,axis=2)
    eval_seed = (2039000 if i<0 else 2030000)+(stream-2)
    ev = Scores(cut, eval_seed)
    path = ev.L(np.concatenate([w[:,:1,:T+1],hist],axis=1))
    pairs = np.empty((2,len(TIMES),len(SITES),4),int)
    for u in (0,1):
        for j,t in enumerate(TIMES):
            a,b = (ev.choice(w[u,k,t]) for k in (1+u,2-u))
            for k in range(len(SITES)):
                pairs[u,j,k] = counts(a,b,a,ev.choice(hist[u,k,t]))
    return dict(siteL=path,sitePairs=pairs,siteCost=np.stack(costs,axis=2))
