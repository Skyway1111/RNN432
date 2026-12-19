"""Swap the third difference only, fixing the native seven observed logit vectors."""
import sys
from time import process_time

import numpy as np

from az.field import unpack
from cubes import PARITY, diff, sample, shape
from triples import COUNT, SAVE, Results, answer, center, digest, stamp, weights


def contrast(w,batch,t):
    h = np.maximum(shape(w,*batch,t),0)
    if t==8:
        h = np.maximum(h@w[1].T+batch[0][:,None,9]*w[0],0)
    completion = -np.einsum('k,knd->nd',PARITY[:7],h[:7])
    return center(diff(h)@w[2].T),center(h[7]@w[2].T),center(completion@w[2].T)


def rates(q,y,task,p):
    den = (y!=task).sum()
    hit = q==y
    wrong2 = (p!=task)&(q!=task)&(y!=task)
    return np.array([hit.mean(),(hit&(y!=task)).sum()/den,((q!=task)&(y==task)).mean(),
                     (((q==y)&wrong2).sum()-((p==y)&wrong2).sum())/len(y)])


def measure(models,test,t):
    parts={}
    x=test[0]
    for tag,w in models.items():
        z = [contrast(w,tuple(v[j:j+4096] for v in test),t)
             for j in range(0,len(x),4096)]
        parts[tag] = tuple(np.vstack(a) for a in zip(*z))
    v,truth,base = parts.pop('N')
    y = truth.argmax(1)
    np.testing.assert_allclose(base,truth-v,atol=1e-10)
    p = base.argmax(1)
    task = answer(x)
    z = {'pair':rates(p,y,task,p)}
    energy = np.sum(v*v)
    for tag,(d,native,_) in parts.items():
        z[tag] = rates((base+d).argmax(1),y,task,p)
        z[tag+'meta'] = np.r_[np.mean(native.argmax(1)==y),np.sum(d*v)/energy,
                              np.sum(d*d)/energy,np.sum((d-v)**2)/energy]
    # Common per-row magnitude in each contest. No access to native interaction size.
    for a,b in (('D9','D10'),('V9','L9')):
        m = np.minimum(*(np.linalg.norm(parts[k][0],axis=1,keepdims=True) for k in (a,b)))
        for k in (a,b):
            d = parts[k][0]
            z[k+'m'] = rates((base+d*m/np.maximum(1e-14,np.linalg.norm(d,axis=1,keepdims=True))).argmax(1),y,task,p)
    return z


def run(dev):
    seed = 1937810 if dev else 1927002
    test = sample(seed,32768)
    print('transfer',seed,digest(*test),'A R false wrong2. meta ownA inner energy relSSE')
    tables=[]
    for i in range(2 if dev else COUNT):
        start = process_time()
        if dev:
            with np.load(SAVE/f'split{i}.npz') as src:
                w={k[:-4]:unpack(src[k][0],16,10) for k in src if k.endswith('4096')}
        else:
            w={k:weights(i,k+'4096') for k in ('N','D9','D10','L9','V9','L10','R')}
            w['other']=weights((i+1)%COUNT,'N4096')
        rows = {t:measure(w,test,t) for t in (8,9)}
        tables.append(rows)
        for t,d in rows.items():
            for tag,v in d.items():
                stamp(f'swap {i} {t+1} {tag}',v)
        print('transfer_cpu',i,process_time()-start)
    b=Results(len(tables))
    for t in (8,9):
        for k in tables[0][t]:
            names = ('ownA','inner','energy','relSSE') if k.endswith('meta') else ('A','R','false','wrong2')
            for j,label in enumerate(names):
                if k.startswith('other'):
                    # Cyclic other-start donors couple adjacent rows.
                    print('descriptive other',t,k,label,np.mean([v[t][k][j] for v in tables]))
                else:
                    b.report(f'swap.{t+1}.{k}.{label}',[v[t][k][j] for v in tables])
    for suffix in ('','m'):
        for j,label in enumerate(('A','R')):
            def gap(t,a,c):
                return np.array([v[t][a+suffix][j]-v[t][c+suffix][j] for v in tables])
            u=gap(8,'D10','D9')
            v=gap(9,'D9','D10')
            b.report('swap.own9.'+suffix+label,u)
            b.report('swap.own10.'+suffix+label,v)
            b.report('swap.did.'+suffix+label,(u+v)/2,0.)
            b.report('swap.L9-V9.'+suffix+label,gap(8,'L9','V9'),0.)
            miss9,miss10 = (np.array([1-h[t]['pair'][j] for h in tables]) for t in (8,9))
            b.report('swap.didRelative.'+suffix+label,(u/miss9+v/miss10)/2)
            b.report('swap.relative9.'+suffix+label,u/miss9)
            b.report('swap.relative10.'+suffix+label,v/miss10)


if __name__=='__main__':
    run('dev' in sys.argv)
