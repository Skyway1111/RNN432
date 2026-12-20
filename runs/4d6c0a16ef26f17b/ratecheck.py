"""Conditional accuracy. Verify the forecast manifest before running the direct integral."""
import sys
import numpy as np
from blind import locked
from design import TMP,D,ARMS,METHODS,digest,inputs,variants,threshold,drives
from price import RATE, before, call
NAMES = (*ARMS,*(METHODS[i] for i in RATE[1:]))
TAGS = ('n','point','actual','mae','mse','bias','peak','true2','estimated2','abeDelta','seDelta')


def fold(n):
    out=[]
    for j in range(n):
        x=np.load(TMP/f'rates{j}.npy')
        out.append((j,digest((x,))))
    text=''.join(f'{j} {h}\n' for j,h in out)
    (D/'rate_lock.txt').write_text(text)
    print('rate forecasts',n,digest((np.frombuffer(text.encode(),np.uint8),)))


def evaluate(w,j,stored,counts):
    ans=[]
    for p,xp in enumerate(stored):
        x=inputs(j,65536,p)
        old=drives(w,x)[1]
        edits=threshold(w,old)[0]
        truth=[]
        for i,t in enumerate(variants(w,j)):
            d=edits[i-2] if i in (2,3) else old if i==0 else drives(t,x)[1]
            r=call(t,d,x,-1,1)[0][:,0]
            truth.append(r)
        truth=np.array(truth)
        np.testing.assert_allclose(truth.sum(1),counts[p,:6,3],atol=1.e-7,rtol=0)
        np.testing.assert_allclose(xp[:6].sum(1),counts[p,:6,4],atol=1.e-7,rtol=0)
        truth=np.concatenate((truth,truth[np.zeros(len(RATE)-1,int)]))
        err=xp-truth
        delta=err-err[0]
        rows=np.stack([np.full(len(err),len(x)),xp.sum(1),truth.sum(1),abs(err).sum(1),
                       (err**2).sum(1),err.sum(1),abs(err).max(1),(truth**2).sum(1),
                       (xp**2).sum(1),abs(delta).sum(1),(delta**2).sum(1)],1)
        ans.append(rows)
    return np.array(ans)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        fold(int(sys.argv[2]))
    else:
        jobs,w,_=locked()
        with np.load(D/'counts.npz') as z: counts=z['audit']
        manifest=dict((int(j),h) for j,h in (s.split() for s in (D/'rate_lock.txt').read_text().splitlines()))
        scores=[]
        for slot,((j,age),v) in enumerate(zip(jobs,w)):
            if age!=65536 or (mode=='quick' and j!=0): continue
            if mode=='score':
                stored=np.load(TMP/f'rates{j}.npy')
            else:
                stored=np.array([before(v,j,inputs(j,age,p)) for p in range(2)])
            assert digest((stored,))==manifest[j]
            scores.append(evaluate(v,j,stored,counts[slot]))
        print('rate scores',digest(scores))
        if mode=='score':
            np.savez_compressed(D/'rates.npz',scores=scores,timing=np.load(TMP/'timing.npy'))
        else:
            with np.load(D/'rates.npz') as z:
                np.testing.assert_array_equal(scores,z['scores'][:len(scores)])
            print('Conditional probabilities and all saved aggregates reproduced')
