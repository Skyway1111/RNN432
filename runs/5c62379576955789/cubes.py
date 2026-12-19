"""Pair completion, gate routing and path interventions on independent replacement cubes."""
from itertools import combinations, product
import sys

import numpy as np

from az.field import unpack
from triples import SAVE, TARGET, answer, center, digest, hidden

PAIRS = np.array(list(combinations(range(8),2)))
BITS = np.array(list(product((0,1),repeat=3)))
PARITY = np.prod(2*BITS-1, axis=1).astype(float)
HIST = np.r_[1.,-1.,-1.,1.]
SCALE = .125


def sample(seed,n,kind='iid'):
    g = np.random.default_rng(seed)
    main = g.standard_normal((n,10))
    ij = PAIRS[g.integers(28,size=n)]
    alt = g.standard_normal((n,3))
    return main,ij,alt


def panel(x,ij,alt,t):
    """Corner 7 takes all main inputs. Other corners use one or more redraws."""
    y = np.broadcast_to(x,(8,len(x),10)).copy()
    rows = np.arange(len(x))
    for j,k in enumerate([ij[:,0],ij[:,1],t]):
        for i in np.nonzero(BITS[:,j]==0)[0]:
            y[i,rows,k]=alt[:,j]
    return y


def diff(a):
    return ((a[7]-a[6])-(a[5]-a[4]))-((a[3]-a[2])-(a[1]-a[0]))


def mixed(a):
    return (a[3]-a[2])-(a[1]-a[0])


def shape(w, x, ij, alt, t):
    """Compute only the four distinct pre-trigger states."""
    a,r,o = w
    grid = panel(x,ij,alt,t)
    d = hidden(w,grid[::2,:,:t].reshape(-1,t)).reshape(4,len(x),16) @ r.T
    before = d[:,None] + np.stack([alt[:,2],x[:,t]])[None,:,:,None]*a
    return before.reshape(8,len(x),16)


def route(w, x, ij, alt,t):
    a,r,o = w
    before = shape(w,x,ij,alt,t)
    h = np.maximum(before,0)
    # Remove the mixed prefix drive ahead of the trigger.
    hp = mixed(before[::2])*.25
    simple = np.maximum(before-np.repeat(HIST,2)[:,None,None]*hp,0)
    if t==9:
        return h, diff(h),diff(simple),None
    h0 = h-PARITY[:,None,None]*diff(h)*SCALE
    def last(z):
        return np.maximum(z@r.T + x[:,None,9]*a,0)
    last0 = last(h0)
    out = last(h)
    return out,diff(out),diff(last0),h0


def hole(w, x, ij, alt, sites):
    """Restrict the held corner to selected receivers (hidden inputs at t<10 allowed)."""
    a,r,o = w
    old = panel(x,ij,alt,9)[:7]
    u = hidden(w,old.reshape(-1,10)).reshape(7,len(x),16)
    pred = -np.einsum('k,knd->nd',PARITY[:7],u)
    selected = np.array(sites)
    prefix = hidden(w,old[-1,:,:9])
    actual = np.maximum(prefix@r[selected].T+x[:,9,None]*a[selected],0)
    return pred@o.T, (actual-pred[:,selected])@o[:,selected].T


def rates(pred,y,a):
    p=pred.argmax(1)
    return np.array([np.mean(p==y), np.mean(p[y!=a]==y[y!=a]),
                     np.mean((p!=a)&(y==a)),np.mean(p==a)])


def ranking(w,v):
    a,r,o = w
    v0 = np.sum(center(o.T)**2,axis=1)
    return [np.argsort(-v0*np.mean(v*v,0)),
            np.argsort(-v0*a*a)]


def pilot(i,n):
    g = np.random.default_rng(1937503)
    for step in (1024,4096):
        with np.load(SAVE/f'd{i}.npz') as data:
            w = unpack(data[f'N{step}'][0],16,10)
        a,r,o = w
        for t in (8,9):
            _,v,_,_ = route(w,*sample(1937500,2048),t)
            pick,strong = ranking(w,v)
            x,ij,alt = sample(1937501,n)
            h,v,u,other = route(w,x,ij,alt,t)
            b = (h[-1]-v)@o.T
            z = h[-1]@o.T
            d = v @ o.T
            g0 = u @ o.T
            y = z.argmax(1)
            label=answer(x)
            if t==9:
                q,k = hole(w,x[:128],ij[:128],alt[:128],pick[:4])
                np.testing.assert_allclose(q,b[:128],atol=1e-10)
                np.testing.assert_allclose(k,v[:128,pick[:4]]@o[:,pick[:4]].T,atol=1e-10)
            energy = np.sum(center(d)**2)
            print('cube',i,step,t+1,'P', np.round(rates(b,y,label),6),
                  'rms', (energy/len(y))**.5, 'after_remove', np.sum(center(g0)**2)/energy,
                  'share',np.sum(center(g0)*center(d))/energy,
                  'pick',pick[:4],'strong',strong[:4])
            shams = np.mean([rates(b+v[:,k]@o[:,k].T,y,label) for k in
                             (g.permutation(16)[:4] for _ in range(8))],0)
            print('plus',i,step,t+1, np.round(np.array([
                rates(b+v[:,pick[:4]]@o[:,pick[:4]].T,y,label),
                rates(b+v[:,strong[:4]]@o[:,strong[:4]].T,y,label),
                shams, rates(b+g0,y,label), rates(z-g0,y,label),
                rates(z-d/8,y,label)])-rates(b,y,label),5).ravel())


if __name__=='__main__':
    for i in sys.argv[2:]:
        pilot(int(i),int(sys.argv[1]))
