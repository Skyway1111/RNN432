"""Exploratory release controls, same development cases as pilot.py."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import numpy as np
from model import prefix,choose,advance,batches,RNG,AGE,transplant,evaluate_simple,HERE


def work(i):
    s=prefix(2440000+i,2440100+i,AGE)
    j=choose(s[0],RNG(2440200+i).normal(size=(2048,10)))
    z={'N':s,'U':s.copy()}
    q=batches(RNG(2440300+i),1024)
    advance(s,AGE,q)
    advance(z['U'],AGE,q,'U',j)
    for key in 'v vR vRow vCol vRest vNotR vA vO vGlobal vLayer'.split():
        z[key]=transplant(z['U'],s,key,j)
    ratio=[(np.mean(z[k][2])/np.mean(z['U'][2]))**.5 for k in z]
    x=RNG(2440500+i).normal(size=(4096,10))
    rng=RNG(2440400+i)
    res=[]
    for t in range(0,2048,256):
        q=batches(rng,256)
        for w in z.values():
            advance(w,AGE+1024+t,q)
        if t+256 in (256,1024,2048):
            res.append([evaluate_simple(w[0],x) for w in z.values()])
    return list(z),np.stack(res),s[0,j],ratio


if __name__=='__main__':
    t=process_time()
    with ThreadPoolExecutor(2) as pool:
        ns,y,b,r=zip(*pool.map(work,range(18)))
    v=np.stack(y)
    z=np.array(b)
    print('pilot v, positive',sum(z>0),'cost',process_time()-t)
    for i,k in enumerate(ns[0]):
        delta=v[:,:,i]-v[:,:,0]
        print(k,np.array(r).mean(0)[i].round(3),*(delta[s].mean(0).round(4) for s in (slice(None),z>0,z<0)))
    np.savez(HERE/'.cache/probe.npz',y=v,r=r,sign=z,names=ns[0])
