"""Repeat the borderline signed forecast on fresh iid inputs with all coefficients fixed."""
import numpy as np

from evaluate import avg
from forecast import SCALES,calibration,contrast,predictions
from grids import tables
from model import CACHE,END,NAMES,forward,lookup,weights
from products import fmt


def score(w,rms,tab,x,pars):
    f = forward(w,x)/rms
    losses = []
    for c in SCALES:
        rank,_,pred = predictions(x*c,f*c,END,pars)
        target = contrast(lookup(tab,x*c)[1]/rms-f*c,rank)
        losses.append({'zero':target**2,**{k:(v-target)**2 for k,v in pred.items()}})
    return avg(losses)


def report(key,d):
    print('repeat',key,'pooled scale D MSE',fmt(d['D']),'relative improvement',
          *(k+'='+fmt(d[k]-d['D'],d[k]) for k in ('zero','gap','rich','richD')),
          'richD vs rich',fmt(d['rich']-d['richD'],d['rich']),flush=True)


if __name__=='__main__':
    pars = dict(np.load(CACHE/'fit.npz'))
    test = []
    for name in NAMES[2:]:
        w = weights(name)
        test.append((w,calibration(w),tables(10,name,END)['G']))
    total = []
    for seed in (967251,967252):
        rng = np.random.default_rng(seed)
        pieces = []
        for j in range(8):
            x = rng.normal(size=(16384,10))
            pieces.append(avg([score(*model,x,pars) for model in test]))
        panel = {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
        report(seed,panel)
        total.append(panel)
    report('both',{k:np.concatenate([v[k] for v in total]) for k in total[0]})
