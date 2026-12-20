"""How much is hidden from an interpreter that keeps the ordered leaders?"""
import sys
import time
from math import gamma
import numpy as np
from scipy.special import ndtr
from study import BASE,D,solve,direct
from panel import ten,prefixes,save,K

def permuted(x,b,k):
    z=x.copy()
    for i,p in enumerate(x):
        ids=np.argsort(p)[:k]
        z[i,ids]=np.random.default_rng([5589300+b,k,i]).permutation(p[ids])
    np.testing.assert_array_equal(np.sort(x),np.sort(z))
    np.testing.assert_array_equal(np.argsort(x)[:,k:],np.argsort(z)[:,k:])
    return z

def relabel(p,order=96):
    z,w=np.polynomial.legendre.leggauss(order)
    r=7*(z+1)
    wt=7*w*r**6*np.exp(-.5*r**2)/(2**2.5*gamma(3.5))
    assert abs(wt.sum()-1)<1e-12
    v=np.sort(p)
    m=ndtr(v[:,-1,None]*r)
    s=ndtr(v[:,-2,None]*r)
    first=(3*m*m*(1-m))@wt
    second=s**3@wt
    tail=(1-first-second)/3
    return np.column_stack([first,second,tail,tail,tail])

def pair(mode='all'):
    old=np.load(D/'p10.npy')
    rows=[]
    for b,name in enumerate(BASE):
        w=ten(b)
        t=time.perf_counter()
        x=prefixes(b)
        y=relabel(x)
        np.testing.assert_allclose(y,relabel(x,128),atol=3e-13,rtol=0)
        out=[]
        for k in (5,4,3):
            z=permuted(x,b,k)
            if mode=='pilot':z=z[:2]
            p=solve(w,10,z,K)
            if mode=='pilot':
                np.testing.assert_allclose(p[:,20:].sum(1),p[:,0],atol=1e-12,rtol=0)
                np.testing.assert_array_equal(relabel(z),relabel(x[:2]))
            else:
                fixed=(x==z).all(1)
                np.testing.assert_array_equal(p[fixed],old[b,fixed])
            out.append(p[:,[0,1,20,21,22,23]])
        rows.append(out)
        print('permutes',name,'wall',time.perf_counter()-t)
        if mode=='pilot':break
    if mode!='pilot':save('pairs',rows)

def score():
    a=np.load(D/'p10.npy')
    alt=np.load(D/'pairs.npy')
    v=a[:,:,0]
    change=alt[:,:,:,0]-v[:,None,:]
    squared=.5*change**2
    n=v.shape[1]
    den=v.var(1,ddof=1)
    print('n10 hidden variance after fixed largest 2,3,4 identities+values and full multiset')
    for b in range(6):
        print(BASE[b],den[b],squared[b].mean(1)/den[b], 'rms, max |change|',
              np.sqrt(2*squared[b].mean(1)),abs(change[b]).max(1))
    rng=np.random.default_rng(5589309)
    draws=[]
    for _ in range(80):
        sq=0.;vsum=0.
        for b in range(6):
            idx=rng.integers(0,n,size=(250,n))
            sq+=squared[b][:,idx].mean(2)
            vsum+=v[b,idx].var(1,ddof=1)
        draws.append((sq/vsum).T)
    obs=squared.mean((0,2))/den.mean()
    draws=np.concatenate(draws)
    std=draws.std(0,ddof=1)
    radius=np.quantile(np.max(abs((draws-obs)/std),1),.95)
    print('pooled fractions point, simultaneous 95% lower and upper')
    print(obs,obs-radius*std,obs+radius*std)
    print('pooled irreducible RMS from missing order alone',np.sqrt(squared.mean((0,2))))
    label=np.array([relabel(prefixes(b)) for b in range(6)])
    yz=np.concatenate([label[:,:,:2].sum(2,keepdims=True),label[:,:,2:]],axis=2)
    assert np.max(a[:,:,20:]-yz)<1e-8
    print('mean best fixed class knowing direction, network',label.max(2).mean(),v.mean())
    print('prefix, suffix1..3 marginal target masses',yz.mean((0,1)))
    print('hit masses and fraction correct groupwise',a[:,:,20:].mean((0,1)),a[:,:,20:].mean((0,1))/yz.mean((0,1)))
    z=alt[:,:,:,2:]-a[:,None,:,20:]
    print('signed decomposition of between-pair squared change by mutually exclusive labels')
    print((z*change[...,None]).mean((0,2))/(change**2).mean((0,2))[:,None])
    b,j=np.unravel_index(np.abs(change[:,0,:]).argmax(),v.shape)
    x=prefixes(b)
    z=permuted(x,b,5)
    print('largest lower permutation witness',BASE[b],j,x[j],z[j],v[b,j],alt[b,0,j,0])
    print('new sum charged B MAC',alt[:,:,:,1].sum()*1e-9)
    p=np.array([x[j],z[j]])
    higher=solve(ten(b),10,p,18,1)
    np.testing.assert_allclose(higher[:,0],[v[b,j],alt[b,0,j,0]],atol=1e-8,rtol=0)
    print('K18 p and total mass witness',higher[:,[0,11]])
    for k in range(2):
        rng=np.random.default_rng([5589310,k])
        hits=0
        for _ in range(16):
            r=rng.normal(size=(32768,10))
            r[:,:7]=np.linalg.norm(r[:,:7],axis=1)[:,None]*p[k]
            hits+=direct(ten(b),10,r).sum()
        print('independent NumPy witness',k,hits,2**19,hits/2**19)

if __name__=='__main__':
    np.set_printoptions(precision=12,linewidth=170)
    globals()[sys.argv[1]](*sys.argv[2:])
