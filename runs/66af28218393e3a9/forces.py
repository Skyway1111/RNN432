"""Frozen initial Jacobian forecasts. No training labels from future minibatches."""
import hashlib
import sys
from collections import OrderedDict
from time import process_time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from az import field
from az.zoo import flat, initialize
from learn import setup
from task import BATCH, CELLS, START, TMP, kernel, projections, switches, zero_force


def panels(n, seed, logrows):
    u = qmc.Sobol(n,seed=seed).random_base2(logrows)
    x = ndtri(u)
    y = switches(1-u)
    a,b,d,_,l,last = projections(u)
    h = np.eye(n)
    cross = n/(n-2)*field.center(x*(x.sum(1,keepdims=True)-x))
    return x,dict(B=b,C=b-d,N=h[y['N']],Z=h[y['Z']],A=a,b=last,c=last-l,H=cross)


def order_pairs(n):
    return np.array([(i,j) for i in range(n) for j in range(n) if i!=j])


def orbit(n, seed, logrows):
    """Stratify ordered A,B positions. Integrate away any effect that misses one of them."""
    pairs = order_pairs(n)
    count = 2**logrows
    p = len(pairs)
    raw = qmc.Sobol(2*n-2,seed=seed).random_base2((p*count-1).bit_length())[:p*count]
    u,other = raw[:,:n],raw[:,n:]
    fourth = np.partition(u,-4,axis=1)[:,-4] if n>3 else np.zeros(len(u))
    mid = ((fourth+1)/2)[:,None]
    radii = abs(u-mid)
    order = np.argsort(np.where(u>fourth[:,None],-radii,1),axis=1)
    a,b,c = order[:,:3].T
    row = np.arange(len(u))
    idx = np.arange(n)[None,:]
    keep = (idx!=a[:,None]) & (idx!=b[:,None])
    i,j = np.repeat(pairs,count,axis=0).T
    other_pos = (idx!=i[:,None]) & (idx!=j[:,None])
    corners = np.array([[-1,-1],[-1,1],[1,-1],[1,1]],float)
    y = np.zeros_like(u)
    y[row,j] = 1
    y[other_pos] = -((idx==c[:,None])[keep]).astype(float)
    yy = np.zeros_like(u)
    yy[row,j] = 1
    yy[other_pos] = -1/(n-2)
    shape = (len(u),4,n)
    hard = np.empty_like(u)
    hard[other_pos] = u[keep]
    pair = np.empty_like(u)
    pair[other_pos] = other.ravel()
    def grid(x,v):
        x[row,i] = x[row,j] = .5
        q = np.broadcast_to(x[:,None],shape).copy()
        q[row,:,i] = mid + radii[row,a,None]*corners[:,0]
        q[row,:,j] = mid + radii[row,b,None]*corners[:,1]
        t = v[:,None,:]*np.prod(corners,axis=1)[None,:,None]
        return ndtri(q.reshape(-1,n)),t.reshape(-1,n)
    return grid(hard,y),grid(pair,yy)


def backward(w,x,h,z,groups=1):
    """Mean logit force in each contiguous group, applied at one fixed state."""
    i,r,o = w
    d = len(i)
    block = len(x)//groups
    def by_group(a):
        return a.reshape(groups,block,-1)
    gi = np.zeros((groups,d))
    gr = np.zeros((groups,d,d))
    go = by_group(z).transpose(0,2,1)@by_group(h[-1])
    v = z@o
    for t in reversed(range(x.shape[1])):
        v *= h[t+1]>0
        g = by_group(v).transpose(0,2,1)
        gi += (g@by_group(x[:,t]))[...,0]
        if t:
            gr += g@by_group(h[t])
            v = v@r
    return np.concatenate((gi,gr.reshape(groups,-1),go.reshape(groups,-1)),1)/block


def orbit_gradients(w,grids):
    result = []
    for x,t in grids:
        h,_ = field.states(w,x)
        result.append(backward(w,x,h,t,x.shape[1]*(x.shape[1]-1)))
    return np.stack(result)


def initial(w,design):
    x,q = design
    h,p = field.states(w,x)
    g = OrderedDict()
    for k in 'BCNZ':
        y = q[k] if k in 'BC' else q[k]-p
        mean, v = field.minibatch(w,x,h,y,BATCH)
        g[k] = mean
        g['v'+k] = v
    for k,y in [('A',q['A']+1/x.shape[1]-p),('P',p-1/x.shape[1]),
                ('b',q['b']),('c',q['c']),('H',q['H'])]:
        g[k] = backward(w,x,h,y)[0]
    # Same Wi,R,O, only two steps of recurrence instead of resetting R itself.
    last = x[:,-2:]
    short = np.zeros((3,len(x),len(w.Wi)))
    for j in range(2):
        short[j+1] = np.maximum(short[j]@w.Wh.T+last[:,j,None]*w.Wi,0)
    for k in 'bc':
        g['two'+k] = backward(w,last,short,q[k])[0]
    return g


def make(d,n,seed,designs):
    flat0 = flat(initialize(seed,(d,n)))
    w = field.unpack(flat0,d,n)
    g = [initial(w,z[0]) for z in designs]
    pairs = np.stack([orbit_gradients(w,z[1]) for z in designs])
    keys = list(g[0])
    grads = np.array([list(a.values()) for a in g])
    zero = np.stack([zero_force(w,z) for z in kernel(n)])
    for x in (grads,pairs,zero):
        assert np.isfinite(x).all()
    return dict(w=flat0,keys=np.array(keys),g=grads,pairs=pairs,zero=zero)


def grids(n,logrows,logorbit,pilot=False):
    off = 900 if pilot else 0
    return [(panels(n,s+n+off,logrows),orbit(n,s+n+off+200,logorbit))
            for s in (1680000,1680100)]


def main():
    setup()
    mode, start, count, logrows, logorbit = sys.argv[1:]
    assert mode in ('pilot','freeze','replay')
    if mode=='pilot':
        assert int(start)>=1689000
    else:
        assert START<=int(start)<START+40
    digest = hashlib.sha256()
    total = process_time()
    for n in sorted({n for d,n in CELLS}):
        timer = process_time()
        designs = grids(n,int(logrows),int(logorbit),mode=='pilot')
        for d,k in CELLS:
            if n!=k:
                continue
            for seed in range(int(start),int(start)+int(count)):
                out = make(d,n,seed,designs)
                dst = TMP/f'force-{seed}-{d}-{n}.npz'
                if mode=='freeze':
                    np.savez(dst,**out)
                elif mode=='replay':
                    with np.load(dst) as stored:
                        for key,v in out.items():
                            np.testing.assert_array_equal(stored[key],v)
                for v in out.values():
                    digest.update(v.tobytes())
                if mode=='pilot':
                    g = out['g'][:,[0,2],d:d+d*d]
                    s = np.linalg.norm(g.mean(0),axis=-1)
                    err = np.linalg.norm(g[0]-g[1],axis=-1)/2
                    print('split_noise',seed,d,n,'B,C',np.round(err/s,4))
        del designs
        print(mode,n,start,count,'cpu_s',round(process_time()-timer,4),flush=True)
    print(mode,start,count,'sha256',digest.hexdigest(),'cpu_s',round(process_time()-total,4),flush=True)


if __name__=='__main__':
    main()
