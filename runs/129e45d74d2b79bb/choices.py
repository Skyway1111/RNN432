"""Where actual paired choices move when the final input is high or low."""
import sys

import numpy as np

from experiments.reversal import advance,cases
from pack import gather,load
from report import Results
from score import FIELDS,unpack
from spec import BASE,HERE,INDEX,SHORT,TEST

PAIRS = [(a,b,SHORT) for a,b in (('AC','KC'),('AC','AE'),('MC','AC'),('VC','AC'),('BC','AC'),
         ('BE','AE'),('FC','RC'),('FE','IE'))]
PAIRS += [(a,b,BASE) for a,b in (('AC','NC'),('FE','IE'),('FE','AE'),('AD','AE'))]


def classify(row,q):
    w = unpack(row)
    h = advance(w,np.zeros((*q.prefix.shape[:2],16)),q.prefix)
    z = advance(w,h[:,None],q.suffix[None])@w.Wo.T
    answer = z.argmax(-1)
    unique = (z==z.max(-1,keepdims=True)).sum(-1)==1
    return np.select([unique&(answer==q.target),unique&(answer==q.target[::-1]),unique&(answer==9)],
                     [0,1,2],default=3).astype(np.int8)


def transitions(data):
    cells = {(arm,t) for a,b,t in PAIRS for arm in (a,b)}
    masses = np.empty((len(data['seeds']),2,len(PAIRS),2,4,4))
    reversal = np.empty((*masses.shape[:3],2))
    for j in (0,1):
        q = cases(9,1,TEST+j,8192)
        weights = q.mass/(2*q.mass.sum(1,keepdims=True))
        shared = np.minimum(*q.mass)
        shared /= shared.sum()
        for i,w in enumerate(data['w']):
            pred = {key:classify(w[INDEX[key]],q) for key in cells}
            def value(a,t,field):
                return data['score'][i,j,INDEX[a,t],FIELDS.index(field)]
            for k,(a,b,t) in enumerate(PAIRS):
                old,new = pred[b,t],pred[a,t]
                before,after = [(c==0).all((0,1)) for c in (old,new)]
                win = shared@(~before&after)
                lose = shared@(before&~after)
                reversal[i,j,k] = [win,lose]
                assert abs(win-lose-(value(a,t,'R10')-value(b,t,'R10')))<1e-12
                for branch,field in enumerate(('H','L')):
                    ids = 4*old[:,branch]+new[:,branch]
                    counts = np.bincount(ids.ravel(),weights=np.tile(weights[branch],2),minlength=16).reshape(4,4)
                    assert abs(counts[0].sum()-value(b,t,field))<1e-12
                    assert abs(counts[:,0].sum()-value(a,t,field))<1e-12
                    masses[i,j,k,branch] = counts
    return masses,reversal


def report(data,masses,reversal):
    r = Results(data)
    print('Descriptive paired transfers across exactly the same histories.')
    print('A-B means moving from B into A. Rows B, columns A. Categories true, other old, final, other/tie.')
    for j,(a,b,t) in enumerate(PAIRS):
        key = f'{a}-{b} +{t}'
        win,lose = reversal[:,:,j].mean(1).T
        r.show(key+' R10 gained',win)
        r.show(key+' R10 lost',lose)
        for k,field in enumerate(('H','L')):
            p = masses[:,:,j,k].mean(1)
            prefix = key+' '+field
            print(prefix,'table',*[f'{v:.7f}' for v in p.mean(0).ravel()])
            r.show(prefix+' other old to true',p[:,1,0])
            r.show(prefix+' true to other old',p[:,0,1])
            via_old = p[:,1,0]-p[:,0,1]
            r.show(prefix+' net via old',via_old)
            r.show(prefix+' net via other',r.delta(a,b,t,field)-via_old)


if __name__=='__main__':
    mode = sys.argv[1]
    data = gather(2) if mode=='check' else load()
    if mode=='report':
        with np.load(HERE/'transfers.npz') as z:
            np.testing.assert_array_equal(z['pairs'],np.array(PAIRS))
            report(data,z['masses'],z['reversal'])
    else:
        m,r = transitions(data)
        print('Conditional and strict transition totals verified',m.shape,r.shape)
        if mode=='prepare':
            np.savez_compressed(HERE/'transfers.npz',pairs=PAIRS,masses=m,reversal=r)
        elif mode=='audit':
            with np.load(HERE/'transfers.npz') as z:
                np.testing.assert_allclose(z['masses'],m,atol=1e-12,rtol=0)
                np.testing.assert_allclose(z['reversal'],r,atol=1e-12,rtol=0)
