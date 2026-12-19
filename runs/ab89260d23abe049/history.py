"""Prediction on multiple rivals. Measure between-leader values separately from new maxima."""
from itertools import combinations, permutations
import sys

import numpy as np

from base import CACHE, NAMES, STARTS, Cases, archive, net, run, step, zoo
from forecast import dot, panels


def cube(w, q, middle):
    """Axes are row, bitmask (one bit per slot, LSB first), [last low/high]."""
    h = run(w,q.x)[:,None]
    upper = q.middle if middle else q.high
    for i in range(3 if middle else 4):
        h = np.concatenate([step(w,h,x[:,i,None,None]) for x in [q.low,upper]],1)
    if middle:
        ends = np.stack([q.low[:,3], q.high[:,3]],axis=-1)
        h = step(w,h[:,:,None],ends[:,None,:,None])
        return dot((h[:,:,:,0]-h[:,:,:,1])/2, q.read(w)[:,None,None])
    return dot((h[:,:,0]-h[:,:,1])/2,q.read(w)[:,None])


def multi(w,q):
    f = cube(w,q,True)
    g = f[:,:,1] - f[:,:,0]
    for k in (2,3):
        ids = np.array(list(combinations(range(3),k)))
        level = q.u[:,ids]
        singles = g[:,2**ids]
        base = np.broadcast_to(g[:,0,None],level.shape[:2])
        yield q.p,base,level,singles,g[:,(2**ids).sum(1)]


def fits(base, u, single):
    return [np.stack([base*v for v in vs],-1) for vs in
            [[1],[1,u.max(-1)],[1,u.sum(-1)],[1,u.max(-1),u.sum(-1)]]] + [
                np.stack([base,single.mean(-1)],-1)]


def train_control(w,dev):
    for p,base,u,single,y in multi(w,dev):
        def fit(x):
            a = (p[:,None,None]**.5)*x
            b = (p[:,None]**.5)*y
            return np.linalg.lstsq(a.reshape(-1,a.shape[-1]), b.ravel(), rcond=None)[0]
        yield list(map(fit,fits(base,u,single)))


def middle(w,q,controls):
    rows = []
    for (p,b,u,s,z),coef in zip(multi(w,q),controls):
        largest = u.max(-1)
        mx = np.take_along_axis(s,u.argmax(-1)[...,None],axis=-1)[...,0]
        add = b - (b[...,None]-s).sum(-1)
        est = dict(top=mx, maxgap=(1-largest)*b, clip=(1-u.sum(-1)).clip(0)*b,
                   forget=(1-u).prod(-1)*b, mean=s.mean(-1), additive=add,
                   clamp=add.clip(np.minimum(b,0),np.maximum(b,0)), first=s[:,:,0],
                   last=s[:,:,-1], zero=0., full=b, minone=s.min(-1))
        for key,x,c in zip(['count','fitMax','fitSum','fitBoth','fitMean'],fits(b,u,s),coef):
            est[key] = x @ c
        stats = {k:p @ ((z-v)**2).mean(1) for k,v in est.items()}
        stats.update({k:p @ x.mean(1) for k,x in [('G0',b),('G',z),('GP',mx),
                     ('GC',est['clip']),('GF',est['forget'])]})
        rows.append(list(stats.values()))
    return list(stats), np.array(rows)


def highs(w,q):
    f = cube(w,q,False)
    p = np.minimum(q.H,q.L)**4
    p /= p.sum()
    sums, cases = [], []
    for k in range(2,5):
        for ids in combinations(range(4),k):
            idx = np.array(ids)
            single = f[:,1<<idx]
            values = q.high[:,idx]
            z = f[:,(1<<idx).sum()]
            largest = np.take_along_axis(single,values.argmax(1)[:,None],axis=1)[:,0]
            predict = dict(mean=single.mean(1), additive=single.sum(1)-(k-1)*f[:,0],
                           zero=0., first=single[:,0], last=single[:,-1],
                           largest=largest, maxsingle=single.max(1))
            stats = {name:(z-v)**2 for name,v in predict.items()}
            stats.update(F0=f[:,0], F1=single.mean(1), Fk=z, mass=np.ones(len(z)))
            a = np.column_stack(list(stats.values()))
            names = list(stats)
            totals = np.zeros(a.shape[1])
            for perm in permutations(range(k)):
                mask = (np.diff(values[:,perm],axis=1)>0).all(1)
                totals += (p*mask) @ a
                sums.append((p*mask) @ a)
                cases.append(''.join(str(7+i) if i<3 else 'X' for i in idx[list(perm)]))
            np.testing.assert_allclose(totals,p@a,rtol=1e-13,atol=1e-11)
    return names,cases,np.array(sums)


def check():
    q = Cases(936008,256)
    w = zoo('example')
    for mid in (True, False):
        f = cube(w,q,mid).reshape(len(q.a),-1)
        for j in range(16):
            if mid:
                mask = (j//2) + (j%2)*8
                hi = np.column_stack([q.middle,q.high[:,3]])
            else:
                mask,hi = j,q.high
            x = np.where((mask>>np.arange(4)) & 1,hi,q.low)
            h = run(w,np.concatenate([q.x,np.repeat(x[:,None],2,1)],2))
            z = h @ w.O.T
            i = np.arange(len(x))
            delta = z[i,:,q.a]-z[i,:,q.b]
            np.testing.assert_allclose((delta[:,0]-delta[:,1])/2,f[:,j],atol=1e-11)
    print('All 32 history masks match full sequences')
    return q


def main(smoke):
    demo = check()
    arms = archive()
    dev = Cases(936006,2048)
    qs = [demo] if smoke else panels('N64')
    full = [demo] if smoke else [Cases(s,8192) for s in (936107,936108)]
    ws = [(name,zoo(name)) for name in NAMES]
    if not smoke:
        ws += [(str(s),net(arms,'N64',s)) for s in STARTS]
    gap,hi = [],[]
    for name,w in ws:
        cs = list(train_control(w,dev))
        m,val = zip(*(middle(w,q,cs) for q in qs))
        h,c,out = zip(*(highs(w,q) for q in full))
        gap.append(val)
        hi.append(out)
        if smoke:
            print(name,'practice MSE',dict(zip(m[0][:5],np.array(val).mean((0,1)).round(3)[:5].tolist())))
    if not smoke:
        assert np.isfinite(gap).all() and np.isfinite(hi).all()
        print('History scores', np.shape(gap), np.shape(hi))
        np.savez_compressed(CACHE/'hist.npz', models=[n for n,_ in ws], gap=gap, middle=m[0],
                            hi=hi, high=h[0], order=c[0])


if __name__ == '__main__':
    main('--smoke' in sys.argv)
