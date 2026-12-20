"""Resolve conservative near-zero support counts at 4x3 by integer lifts."""
import numpy as np
from time import process_time
from bounds import exact_units
from cases import Data, HERE, Net, ROOT, weights
from score import META, SMALL


def exact(net, obs, ends, y):
    n = len(obs)
    flat = np.r_[net.a,net.R.ravel(),net.O.ravel()]
    w, den = exact_units(flat)
    A, R, O = w[:4], w[4:20].reshape(4,4), w[20:].reshape(3,4)
    x, _ = exact_units(np.c_[obs,ends])
    pp = np.stack((x[:,:2],x[:,1::-1]),1)
    h1 = np.maximum(0, pp[:,:,0,None]*A)
    h2 = np.maximum(0, h1@R.T+pp[:,:,1,None]*A*den)
    r = h2@R.T
    a = A*den**2
    v = (r[:,:,None]+x[:,None,2:,None]*a).reshape(n,4,4)
    out = np.maximum(v,0)@O.T
    idx = np.arange(n)[:,None],np.arange(4),y
    margins = out[idx][:,:,None]-out
    margins[idx] = 1
    assert not (margins.min((1,2))>0).any()
    rad = abs(r[:,0]-r[:,1])
    cut = -x[:,:2,None]*a
    low = np.maximum(-rad,cut.min(1)-r.min(1))
    high = np.minimum(rad,cut.max(1)-r.max(1))
    mobile = (low<=0) & (high>=0)
    lo, hi = np.where(mobile, low, 0),np.where(mobile, high, 0)
    pair = margins[np.arange(n)[:,None],np.arange(4),y[:,[1,0,3,2]]]
    order = (pair[:,:2]+pair[:,2:]).min(1)
    move = np.stack((a>0,a<0,a>0,a<0))
    for k in range(3):
        w = (O[y]-O[k])*move
        margins[:,:,k] += np.maximum(lo[:,None]*w,hi[:,None]*w).sum(2)
    cap = margins.min((1,2))
    strict = (cap>0) & (order>0)
    weak = (cap>=0) & (order>=0)
    dark = (v.max(2)<=0).any(1)
    return np.array([n,strict.sum(),weak.sum(),(weak & ~strict & dark).sum(),
                     (weak & ~strict & (order==0)).sum(),(weak & ~strict & (cap==0)).sum()])


def run():
    start = process_time()
    ids, ws = weights('S')
    with np.load(HERE/'test_S.npz') as z:
        m = np.unpackbits(z['joint'],axis=-1).astype(bool)
        meta = z['meta']
    for panel in (0,1):
        rows = []
        for i,w in enumerate(ws[:,0]):
            subset = ~m[i,panel,0]&m[i,panel,-1]
            if not subset.any():
                continue
            raw = Data(ROOT+2000+panel*1000+384+i,SMALL,3)
            p,hl = raw.p[:SMALL[0]][subset],raw.hl[subset]
            a = p.argmax(1)
            y = np.stack((a,1-a,1-a,a),1)
            row = exact(Net.read(w),p,hl,y)
            assert row[1] <= meta[i,panel,META.index('supportG')]
            rows.append(row)
        print('4x3 exact',panel,'G, strict support, weak support, weak-only with dark ending / order zero / cap zero',
              np.sum(rows,0),'guarded',int(meta[:,panel,META.index('supportG')].sum()))
    print('CPU',process_time()-start)


if __name__=='__main__':
    run()
