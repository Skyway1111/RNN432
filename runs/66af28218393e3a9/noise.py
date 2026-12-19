"""Frozen-state contrast predictions with Adam memory and stochastic gradient power."""
import hashlib
import sys
from time import process_time

import numpy as np

from az import field
from forces import order_pairs, panels
from learn import rate, setup
from task import BATCH, CELLS, START, STOPS, TMP, switches
from scipy.special import ndtr

COLUMNS = ('den','LF','JI','K','mse')


def memory(d,t):
    # Reverse accumulation of sensitivity to each minibatch descent.
    out = np.zeros(t)
    future = 1.
    tail = 0.
    for i in reversed(range(t)):
        lr = rate(d,i)
        tail = .9*tail + lr*future/(1-.9**(i+1))
        out[i] = .1*tail
        future *= 1-.001*lr
    return out


def epsilon(d,t):
    c = memory(d,t)
    return (c@c)/BATCH/c.sum()**2


def example_grads(w,x,h,v):
    g = field.backward(w,h,v)
    di = np.einsum('bti,bt->bi',g,x)
    dr = g.transpose(0,2,1)@h[:-1].transpose(1,0,2)
    do = v[:,:,None]*h[-1][:,None,:]
    return np.concatenate((di,dr.reshape(len(x),-1),do.reshape(len(x),-1)),1)


def power(w,design,p):
    x,y = design
    h,_ = field.states(w,x)
    hard = example_grads(w,x,h,y['N']-y['Z'])
    pair = example_grads(w,x,h,y['B']-y['C'])
    z = switches(ndtr(-x))
    fl,ij = ((z[a]!=z['N']).astype(float)-(z[b]!=z['N']) for a,b in ('LF','JI'))
    stats = []
    for s in (1.,p):
        g,u = hard*s,pair*s
        den = np.einsum('ij,ij->i',g,g)
        stats.append([den.mean(),np.mean(den*fl),np.mean(den*ij),
                      np.einsum('ij,ij->',u,g)/len(x),np.einsum('ij,ij->',u-g,u-g)/len(x)])
    return np.array(stats)


def signal(n,raw,p):
    pairs = order_pairs(n)
    # g, h are the ordered-position contributions on the two independent grids.
    g,h = raw.transpose(1,0,2,3)
    ga,ha = g.mean(1),h.mean(1)
    lf = (g[:,pairs.min(1)==n-2].sum(1)-g[:,pairs.max(1)==1].sum(1))/len(pairs)
    ji = (g[:,pairs.max(1)==n-1].sum(1)-g[:,pairs.min(1)==0].sum(1))/len(pairs)
    def cross(x,y):
        return ((x[0]*s)@(y[1]*s)+(x[1]*s)@(y[0]*s))/2
    stats = []
    for s in (1.,p):
        stats.append([cross(x,ga) for x in (ga,lf,ji,ha)]+[cross(ga-ha,ga-ha)])
    return np.array(stats)


def pilot():
    for d in (8,16):
        for t in STOPS:
            v = np.random.default_rng(1689024).normal(size=t)
            w = m = 0.
            for j,r in enumerate(v):
                lr = rate(d,j)
                m = .9*m+.1*r
                w = w*(1-.001*lr)+lr*m/(1-.9**(j+1))
            assert abs(w-memory(d,t)@v)<1e-14
            print('memory',d,t,'epsilon',epsilon(d,t),'effective batches',1/(BATCH*epsilon(d,t)))
    from az.zoo import initialize,flat
    for d,n in ((8,3),(16,10)):
        w = field.unpack(flat(initialize(1689023,(d,n))),d,n)
        x,y = panels(n,1689025,8)
        h,_ = field.states(w,x)
        t = y['N']-y['Z']
        grads = example_grads(w,x,h,t)
        g,v = field.minibatch(w,x,h,t)
        np.testing.assert_allclose(grads.mean(0),g,atol=1e-14)
        np.testing.assert_allclose(g**2+grads.var(0)/BATCH,v,atol=1e-14)
        p = 1/(1e-8+np.sqrt(v))
        a = power(w,(x,y),p)
        np.testing.assert_allclose(a[1,0],np.mean(np.sum((grads*p)**2,axis=1)),rtol=1e-13)
        print('moment check',d,n,'passed')


def main(count):
    values = []
    start = process_time()
    for d,n in CELLS:
        designs = [panels(n,s+n,13) for s in (1682000,1682100)]
        row = []
        for seed in range(START,START+count):
            with np.load(TMP/f'force-{seed}-{d}-{n}.npz') as fr:
                w = field.unpack(fr['w'],d,n)
                v = fr['g'][:,[list(fr['keys']).index(k) for k in ('vN','vZ')]].mean((0,1))
                p = 1/(np.sqrt(v)+1e-8)
                s = signal(n,fr['pairs'],p)
            row.append(np.stack([s]+[power(w,design,p) for design in designs]))
        values.append(row)
        print('signal and power',d,n,count,'cpu_s so far',round(process_time()-start,3),flush=True)
    data = np.array(values)
    assert np.isfinite(data).all()
    print('Supplement hash',hashlib.sha256(data.tobytes()).hexdigest(),data.shape)
    np.savez_compressed(TMP/'noise.npz',data=data)


if __name__=='__main__':
    setup()
    if sys.argv[1]=='pilot':
        pilot()
    else:
        main(int(sys.argv[1]))
