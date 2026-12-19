"""Predict the signed effect of projecting scores onto position-specific pair functions."""
from functools import cache
from hashlib import sha256
import numpy as np
from scipy.special import ndtr
from scipy.integrate import cumulative_simpson

from grids import tables
from model import CACHE, END, STOPS, NAMES, center, forward, lookup, weights

SCALES = (.6,1.,1.4)


@cache
def integral(n):
    t = np.linspace(-12,12,98305)
    p = ndtr(t)
    return t, *(cumulative_simpson(p**k,x=t,initial=0.) for k in (n-3,n-2))


def demotion_edit(x):
    """P2 D - D, D_i = x_i - 2(x_i - second)_+, via all adjacent rank differences."""
    n = x.shape[1]
    rank = (-x).argsort(1)
    v = np.take_along_axis(x,rank,axis=1)
    t,i,j = integral(n)
    assert np.max(abs(v)) < 12
    u = np.diff(np.interp(v,t,i),axis=1)
    b = np.diff(np.interp(v,t,j),axis=1)
    gap = v[:,0]-v[:,1]
    adj = 2*(np.arange(n-2,-1,-1)*u-(n-3)*b)
    adj[:,0] += 2*gap
    delta = np.zeros_like(x)
    np.put_along_axis(delta,rank[:,1:],-adj.cumsum(axis=1),axis=1)
    return rank,gap,adj[:,0],center(delta)


def contrast(z,rank):
    r = np.arange(len(z))
    return z[r,rank[:,0]]-z[r,rank[:,1]]


def panels(n,count):
    return np.concatenate([np.random.default_rng(s+n).normal(size=(count,n)) for s in (966200,966300)])


def calibration(w):
    n = len(w[-1])
    x = np.random.default_rng(966000+n).normal(size=(32768,n))
    return np.sqrt(np.mean(forward(w,x)**2))


def designs(x,f):
    """Unedited logits f in fixed, per-model RMS units. No projected logits used."""
    rank,gap,d,delta = demotion_edit(x)
    a,b,c = np.take_along_axis(x,rank[:,:3],axis=1).T
    z = np.sort(f,axis=1)
    gapz = z[:,-1]-z[:,-2]
    orig = contrast(f,rank)
    other = b-c
    height = (a+b)/2
    rms = np.sqrt(np.mean(f**2,axis=1))
    ux = np.sqrt(np.mean(x**2,axis=1))
    pos = np.eye(x.shape[1])[rank[:,:2],1:].reshape(len(x),-1)
    poly = np.column_stack([height**i*gap**j for i in range(4) for j in range(5-i)])
    rich = np.column_stack([poly,other,other**2,other*gap,other*height,
                            np.minimum(gap,other),x.mean(1),ux,rms,orig,gapz,abs(orig),orig*gap,
                            orig*height,orig*ux,gapz*height,pos,pos*gap[:,None]])
    return rank,delta,{'gap':gap[:,None], 'D':d[:,None], 'rich':rich, 'richD':np.c_[rich,d]}


def solve(cols,y):
    return np.linalg.lstsq(cols,y,rcond=1e-9)[0]


def fit():
    x = np.random.default_rng(966110).normal(size=(32768,10))
    pars = {}
    d2 = dy = 0.
    for t in STOPS:
        rows = []
        for name in NAMES[:2]:
            w = weights(name,t)
            s = calibration(w)
            f = forward(w,x)/s
            g = lookup(tables(10,name,t)['G'],x)[1]/s
            rank,_,feat = designs(x,f)
            rows.append((feat,contrast(g-f,rank)))
        y = np.concatenate([r[1] for r in rows])
        for key in feat:
            cols = np.concatenate([r[0][key] for r in rows])
            pars[f'{key}_{t}'] = solve(cols,y)
            if key=='D':
                d2 += np.sum(cols**2)
                dy += cols[:,0] @ y
        print('fit',t,'gap',*pars[f'gap_{t}'],'D',*pars[f'D_{t}'],'rms',np.sqrt(np.mean(y*y)))
    pars['fixed'] = np.array([dy/d2])
    print('time-blind beta',*pars['fixed'])
    np.savez(CACHE/'fit.npz',**pars)
    return pars


def predictions(x,f,t,pars):
    rank,delta,feat = designs(x,f)
    preds = {key:mat @ pars[f'{key}_{t}'] for key,mat in feat.items()}
    preds['fixed'] = feat['D'] @ pars['fixed']
    preds['final'] = feat['D'] @ pars[f'D_{END}']
    return rank,delta*pars[f'D_{t}'][0],preds


def freeze(pars):
    out = {}
    print('frozen predictions n=10 (delta vector and all scalar forecasts in order .6,1,1.4)')
    for t in STOPS:
        x = panels(10,32768 if t==END else 16384)
        for name in (NAMES[2:] if t==END else NAMES[2:5]):
            w = weights(name,t)
            rms = calibration(w)
            f = forward(w,x)/rms
            h = sha256()
            for c in SCALES:
                rank,delta,preds = predictions(x*c,f*c,t,pars)
                for v in [delta,*preds.values()]:
                    h.update(v.tobytes())
            out[f'{name}_{t}'] = h.hexdigest()
            print('frozen',name,t,rms,h.hexdigest(),flush=True)
    np.savez(CACHE/'digests.npz',**out)


if __name__=='__main__':
    freeze(fit())

