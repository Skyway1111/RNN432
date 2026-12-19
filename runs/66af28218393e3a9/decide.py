"""Two common out-of-sample panels. Decision code = first argmax + 16 times tie."""
from functools import lru_cache
import hashlib
import sys
from time import process_time

import numpy as np

from task import CELLS, EXTRA, MAIN, START, TMP, switches
from scipy.special import ndtr

ROWS = 8192
ARMS = MAIN+EXTRA


@lru_cache(maxsize=8)
def panels(n):
    return [(x,switches(ndtr(-x))) for x in
            [np.random.default_rng(s+n).standard_normal((ROWS,n)) for s in (1684000,1684100)]]


def predict(p,d,x):
    i = p[:d]
    r = p[d:d+d*d].reshape(d,d)
    o = p[d+d*d:].reshape(-1,d)
    out = np.empty(len(x),np.uint8)
    for start in range(0,len(x),2048):
        v = x[start:start+2048].T
        h = np.maximum(v[0,:,None]*i,0)
        for token in v[1:]:
            h = h@r.T
            h += token[:,None]*i
            np.maximum(h,0,out=h)
        z = h@o.T
        assert np.isfinite(z).all()
        best = np.argmax(z,axis=1)
        row = np.arange(len(z))
        tied = (z==z[row,best,None]).sum(1)>1
        out[start:start+len(z)] = best+16*tied
    return out


def score(d,n,seed):
    with np.load(TMP/f'train-{seed}-{d}-{n}.npz') as data:
        weights = np.vstack([data['initial'],data['snap'][1:,0].reshape(2*len(ARMS),-1)]).astype(float)
    return np.array([[predict(p,d,x) for p in weights] for x,_ in panels(n)])


def recount(d,n,seed,stored):
    import torch as th
    from az import field, model
    with np.load(TMP/f'train-{seed}-{d}-{n}.npz') as data:
        ps = [data['initial'],*data['snap'][1,0],*data['snap'][2,0]]
    models = [field.unpack(p.astype(float),d,n) for p in ps]
    errors = 0
    for j,(x,_) in enumerate(panels(n)):
        for start in range(0,len(x),1024):
            v = th.from_numpy(x[start:start+1024]).expand(len(ps),-1,-1)
            z = model.logits(models,v)
            high = z.topk(2,dim=2).values
            code = z.argmax(2)+16*(high[:,:,0]==high[:,:,1])
            errors += np.count_nonzero(code.numpy()!=stored[j,:,start:start+1024])
    return errors


def main():
    mode, start, count = sys.argv[1:]
    assert mode in ('eval','recount')
    if mode=='recount':
        from learn import setup
        setup()
    digest = hashlib.sha256()
    for seed in range(int(start),int(start)+int(count)):
        timer = process_time()
        total = errs = 0
        for d,n in CELLS:
            dst = TMP/f'decide-{seed}-{d}-{n}.npy'
            if mode=='eval':
                codes = score(d,n,seed)
                np.save(dst,codes)
            else:
                codes = np.load(dst)
                errs += recount(d,n,seed,codes)
            total += codes.size
            digest.update(codes.tobytes())
        print(mode,seed,'choices',total,'errors',errs,'cpu_s',round(process_time()-timer,3),flush=True)
        assert errs==0
    print(mode,start,count,'sha256',digest.hexdigest())


if __name__=='__main__':
    main()
