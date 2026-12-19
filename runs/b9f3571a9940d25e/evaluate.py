"""FP64 evaluation of both choices and parameter changes, retaining individual starts."""
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np

from az.field import unpack
from az.zoo import flat, initialize
from checks import labels
from core import CACHE, CELLS, STEPS, arms, keys, pairs, setup, split

SIZES = {128: 1024, 256: 1024, 512: 8192, 1024: 2048, 2048: 4096}
PANELS = (947100,947200)


def logits(w, x):
    wi, wh, wo = w
    h = np.zeros((len(x),len(wi)))
    for v in x.T:
        h = h @ wh.T
        h += v[:,None]*wi
        np.maximum(h,0,out=h)
    return h @ wo.T


def sign(u,v):
    return .5*(1+np.mean(np.sign(u)*np.sign(v),axis=-1))


def ratio(a,b):
    return a/b if b else np.nan


def movement(d,n,i,a,b,ap,bp,diag):
    u,v = a-i,b-i
    s,t = a-ap,b-bp
    values = {}
    for part,sl in split(d,n).items():
        values['s'+part] = sign(u[sl],v[sl])
        values['late'+part] = sign(s[sl],t[sl])
        values['zero'+part] = np.mean((u[sl]==0)|(v[sl]==0))
        values['cos'+part] = ratio(u[sl]@v[sl],np.linalg.norm(u[sl])*np.linalg.norm(v[sl]))
        values['size'+part] = np.linalg.norm(u[sl])
        values['diff'+part] = np.linalg.norm(u[sl]-v[sl])
    values['rmsdiff'] = np.linalg.norm(u-v)/np.sqrt(len(u))
    values['ab'] = np.linalg.norm(u-v)
    values['an'] = np.linalg.norm(u)
    values['bn'] = np.linalg.norm(v)
    for j,k in enumerate(('grad','ema','rms','adam')):
        values[k] = np.linalg.norm(diag[:,:,j],axis=1).mean()
        for m,tag in enumerate('iro'):
            values[k+tag] = diag[:,m,j].mean()
    return values


def output(w, x, y, z):
    a = logits(w,x)
    r = np.arange(len(x))
    pick = a.argmax(1)
    m = a[r,pick]
    strict = (a==m[:,None]).sum(1)==1
    logz = np.log(np.exp(a-m[:,None]).sum(1))+m
    gap = a[r,y]-a[r,z]
    rank = (x>x[r,pick,None]).sum(1)
    n = x.shape[1]
    metrics = dict(y=np.mean(pick==y),z=np.mean(pick==z),cey=np.mean(logz-a[r,y]),
                   cez=np.mean(logz-a[r,z]),q=np.sign(gap).mean(),gap=gap.mean(),
                   margin=np.mean(np.abs(gap)),conf=np.exp(m-logz).mean(),
                   scale=np.sqrt(np.mean((a-a.mean(1,keepdims=True))**2)),
                   tied=1-strict.mean(),max=np.mean(rank==0),third=np.mean(rank==2),
                   modal=np.bincount(pick,minlength=n).max()/len(r))
    return pick,strict,rank,metrics


def observations(n, y, yr, baseline, left, right):
    a,sa,ra,ma = left
    b,sb,rb,mb = right
    same = a==b
    moved = a!=baseline
    error = a!=y
    both = error & (a!=yr)
    freq = lambda pick: np.bincount(pick,minlength=n)/len(a)
    out = dict(c=same.mean(),strict=np.mean(same&sa&sb),bothstrict=np.mean(sa&sb),
               f=ratio((error&same).sum(),error.sum()),errors=error.mean(),
               wrong=(error&same).mean(),f2=ratio((both&same).sum(),both.sum()),
               err2=both.mean(),new=ratio((moved&same).sum(),moved.sum()),
               newf=ratio((moved&same&error).sum(),(moved&error).sum()),
               move=moved.mean(),moveZ=np.mean(b!=baseline),chance=freq(a)@freq(b),
               rankchance=freq(ra)@freq(rb),flip=np.mean(a==yr))
    for label, data in (('Y',ma),('Z',mb)):
        out.update((label+k,v) for k,v in data.items())
    return out


def scoring_pairs(n,t):
    result = {p:(p+'Y',p+'Z') for p in pairs(n,t)}
    if t<=1024:
        for p in ('H' if n==3 else 'HE'):
            result[p+'r'] = p+'Z',p+'R'
            result[p+'i'] = p+'Y',p+'R'
    return result


def panel(n, seed):
    x = np.random.default_rng(seed+n).standard_normal((max(SIZES.values()),n))
    y,z = labels(x)
    yr,_ = labels(-x)
    return x,y,z,yr


def score(d,n,w,g,test):
    kmap = {k:j for j,k in enumerate(keys(n))}
    blocks = {}
    for j,t in enumerate(STEPS):
        size = SIZES[t]
        x,y,z,yr = [v[:size] for v in test]
        prev = STEPS[j-1] if j else 0
        left = defaultdict(list)
        right = defaultdict(list)
        data = defaultdict(list)
        for run,diagnostics in zip(w,g):
            base = logits(unpack(run[0],d,n),x).argmax(1)
            obs = {k:output(unpack(run[kmap[k,t]],d,n),x,y,z) for k in arms(n,t)}
            for p,(a,b) in scoring_pairs(n,t).items():
                ai,bi = kmap[a,t],kmap[b,t]
                ap,bp = (kmap[a,prev],kmap[b,prev]) if j else (0,0)
                s = movement(d,n,run[0],run[ai],run[bi],run[ap],run[bp],diagnostics[[ai,bi]])
                s.update(observations(n,y,yr,base,obs[a],obs[b]))
                data[p].append(s)
                left[p].append(obs[a][0])
                right[p].append(obs[b][0])
        for p,rows in data.items():
            # Same inputs, all other initializations. Remove the matched term exactly.
            a,b = np.stack(left[p]),np.stack(right[p])
            counts = np.stack([(b==i).sum(0) for i in range(n)])
            leave = (counts[a,np.arange(size)]-(a==b))/(len(rows)-1)
            for s,frac,choice in zip(rows,leave,a):
                s['loo'] = frac.mean()
                s['loof'] = frac[choice!=y].mean()
            blocks[d,n,t,p] = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    return blocks


def save(dest, all_panels):
    ref = all_panels[0]
    metrics = list(next(iter(ref.values())))
    names = ['_'.join(map(str,k)) for k in ref]
    values = np.array([[[p[group][k] for k in metrics] for group in ref] for p in all_panels])
    np.savez_compressed(dest, values=values, names=names, metrics=metrics)
    print('stored',values.shape,'nonfinite counts (zero denominators)',
          {k:int((~np.isfinite(values[:,:,i])).sum()) for i,k in enumerate(metrics)
           if not np.isfinite(values[:,:,i]).all()})


def load(path):
    with np.load(path) as src:
        a,names,metrics = [src[k] for k in ('values','names','metrics')]
    result = {}
    for i,name in enumerate(names):
        d,n,t,p = name.split('_')
        result[int(d),int(n),int(t),p] = {str(k):a[:,i,j] for j,k in enumerate(metrics)}
    return result


def main(src, dest):
    all_panels = [{},{}]
    for d,n in CELLS:
        clock = time.process_time()
        if src is None:
            # No new initialization or training results in a scoring dry run.
            rows = [flat(initialize(j,(d,n))) for j in range(5)]
            w = np.stack([[rows[(i+j)%5] for i in range(len(keys(n)))] for j in range(3)])
            g = np.zeros((*w.shape[:2],3,4))
        else:
            with np.load(src/f'weights{d}_{n}.npz') as data:
                w,g = data['w'].astype(float),data['g'].astype(float)
        for trial,seed in zip(all_panels,PANELS):
            trial.update(score(d,n,w,g,panel(n,seed)))
        print('score',d,n,len(w),'cpu_s',round(time.process_time()-clock,3),flush=True)
    save(dest,all_panels)


if __name__ == '__main__':
    setup()
    main(None if sys.argv[1]=='pilot' else Path(sys.argv[1]),Path(sys.argv[2]))
