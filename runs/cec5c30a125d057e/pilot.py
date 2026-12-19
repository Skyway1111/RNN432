from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys
import numpy as np
from model import (prefix, choose, advance, batches, RNG, AGE, actions,
                   evaluate_simple, HERE)

ARMS='NUHRLGAI'
SWAPS='mom v m row a out else col block inputs R norm gain scale tilt'.split()


def run(i):
    age=AGE
    s=prefix(2440000+i,2440100+i,age)
    j=choose(s[0],RNG(2440200+i).normal(size=(2048,10)))
    z={a:s.copy() for a in ARMS}
    rng=RNG(2440300+i)
    q=batches(rng,1024)
    ref=None
    meta={}
    worst={}
    for arm,w in z.items():
        g=advance(w,age,q,arm,j,ref,log=True)
        if arm=='U':
            ref=g
        if arm not in 'NU':
            v=g[:,1:3];u=ref[:,1:3]
            if arm=='G': v=np.linalg.norm(v,axis=1);u=np.linalg.norm(u,axis=1)
            if arm!='A':
                worst[arm]=abs(v/u-1).max()
            if arm in 'HRAI':
                worst[arm+'raw']=abs(abs(g[:,0])-abs(ref[:,0])).max()
        meta[arm]=np.r_[np.mean(abs(g),axis=0),g[:,5].sum()]
    del q
    z.update(actions(z,j,SWAPS))
    y=[]
    x=RNG(2440500+i).normal(size=(4096,10))
    y.append([evaluate_simple(w[0],x) for w in z.values()])
    rng=RNG(2440400+i)
    for t in range(0,2048,256):
        q=batches(rng,256)
        for w in z.values():
            advance(w,age+1024+t,q)
    y.append([evaluate_simple(w[0],x) for w in z.values()])
    return list(z),np.array(y),np.array(list(meta.values())),np.array(list(worst.values())),s[0,j]


def report(n):
    start=process_time()
    with ThreadPoolExecutor(2) as pool:
        result=[]
        for i,a in enumerate(pool.map(run,range(n))):
            result.append(a)
            print('pilot',i+1,round(process_time()-start,3),flush=True)
    names,y,c,err,sign=zip(*result)
    ns=names[0];y=np.array(y);sign=np.array(sign)
    print('mean doses',np.array(c).mean(0),'max step errors',np.max(err,0))
    print('positive',(sign>0).sum(),'negative',(sign<0).sum())
    print('release +2048, all pos neg as deltas')
    for i,k in enumerate(ns):
        row=y[:,:,i]-y[:,:,0]
        print(k,*[row[p].mean(0).round(4) for p in (slice(None),sign>0,sign<0) if len(row[p])])
    np.savez(HERE/'.cache/pilot.npz',arms=ns,y=y,sign=sign,err=err,c=c)


if __name__=='__main__': report(int(sys.argv[1]))
