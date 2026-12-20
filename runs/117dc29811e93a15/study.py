"""Spherical probability for three symbolic suffix inputs plus a random prefix norm."""
from pathlib import Path
from fractions import Fraction as F
from functools import cache
from math import comb, pi, sqrt
import ctypes as ct
import hashlib
import os
import sys
import time
import numpy as np

D=Path(__file__).parent
TMP=Path(os.environ['TMPDIR'])
arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
lib=ct.CDLL(str(TMP/'lib.so'))
lib.solve.argtypes=[ct.c_int]*3+[arr,arr,ct.c_int,arr,ct.c_int,ct.c_double,arr]
lib.solve.restype=None
BASE=['example']+['s'+str(b) for b in range(5)]
fields='forecast mac cuts leaves wins faces edges splits slim negative missing check dark used gate1 gate2 gate3 rank1 rank2 rank3 prefix last3 last2 last1'.split()

def moment(j):
    if j%2:
        return F(0)
    return F(comb(j,j//2), (j//2+1)*2**j)

@cache
def flux(n,k):
    """3r f(r) - (1-r²)f'(r) = r^m / E|U|^m - T_{k+1}(2r-1)/E T_{k+1}(2U-1)."""
    m=n-4
    assert k>=m-1
    h=[F(0)]*(k+2)
    if m%2:
        # 4/pi times integral r^m sqrt(1-r²) dr over [0,1].
        q=F(4,3)
        for i in range(3,m+1,2): q*=F(i-1,i+2)
        h[m]=1/q
        error=0
    else:
        prev=[1]+[0]*(k+1)
        cur=[-1,2]+[0]*k
        for _ in range(k):
            prev,cur=cur,[4*(cur[j-1] if j else 0)-2*x-y for j,(x,y) in enumerate(zip(cur,prev))]
        den=sum(a*moment(i) for i,a in enumerate(cur))
        error=float(abs(1/den))
        h=[-v/den for v in cur]
        h[m]+=1/moment(m)
    a=[F(0)]*(k+3)
    for j in range(k+1,0,-1):
        a[j-1]=(h[j]+(j+1)*a[j+1])/(j+2)
    assert -a[1]==h[0]
    co=np.array(a[:k+1],dtype='d')
    if m%2: co*=pi
    return co,error

def solve(w,n,prefix,k=12,audit=0,eps=2e-14):
    w=np.ascontiguousarray(w,dtype='d')
    pre=np.ascontiguousarray(prefix,dtype='d').reshape(-1,n-3)
    d=int(round((sqrt((n+1)**2+4*w.size)-n-1)/2))
    assert w.size==d*(d+n+1)
    np.testing.assert_allclose(np.linalg.norm(pre,axis=-1),1,rtol=1e-12,atol=1e-12)
    coef,err=flux(n,k)
    out=np.empty((len(pre),24))
    lib.solve(len(pre),n,d,w,pre,k,coef,audit,eps,out)
    assert np.isfinite(out).all()
    return out

def weights(b):
    with np.load('data/models.npz') as z:
        return np.concatenate([z[f'{BASE[b]}.{p}'].ravel() for p in ('Wi','Wh','Wo')])

def directions(key,count,n):
    x=np.random.default_rng(key).normal(size=(count,n-3))
    return x/np.linalg.norm(x,axis=1,keepdims=True)

def direct(w,n,x):
    d=int(round((sqrt((n+1)**2+4*w.size)-n-1)/2))
    h=np.zeros((len(x),d))
    wi=w[:d]
    wh=w[d:d+d*d].reshape(d,d)
    wo=w[d+d*d:].reshape(n,d)
    for a in x.T:h=np.maximum(a[:,None]*wi+h@wh.T,0)
    return (h@wo.T).argmax(1)==x.argsort(axis=1)[:,-2]

def check():
    for k in [4,6,8,10,11,12,14,16,18,22]:
        co,err=flux(4,k)
        print('degree',k,'uniform abs bound',format(err,'.10g'),'max |coef|',abs(co).max())
    # Constant, last sign, all negative hidden, exact ties, and an output-only identity.
    ds=np.array([[1.],[-1.]])
    for w in [np.zeros(36),np.ones(36),np.array([1.,0,0,0]+[0.]*16+[0.,0,0,0]+[1.,0,0,0]+[0.]*8)]:
        a=solve(w,4,ds,16,1)
        print('null',a[:,0],'sum',a[:,11],'negative',a[:,9],'leaves',a[:,3])
        np.testing.assert_allclose(a[:,11],1,atol=1e-10,rtol=0)
        if w[1]==1 or not w[0]:
            assert abs(a[:,0].mean()-.25)<1e-10
    rng=np.random.default_rng(5580000)
    for n in [4,5,6,10]:
        d=4
        w=rng.normal(size=d*(d+1+n))
        dr=directions(5580001+n,3,n)
        for k in (6,12,17):
            a=solve(w,n,dr,k,1)
            print('random',n,k,a[:,0], 'mass', a[:,11], 'neg',a[:,9], 'ops',a[:,1].mean())
            assert max(abs(a[:,11]-1))<=flux(n,k)[1]+1e-9
        for p,est in zip(dr,a[:,0]):
            x=rng.standard_normal((131072,n))
            x[:,:n-3]=np.linalg.norm(x[:,:n-3],axis=1)[:,None]*p
            m=direct(w,n,x).mean()
            print('iid',n,m,est,m-est)
            assert abs(m-est)<.009

def pilot():
    for n,w in [(4,np.load(TMP/'pilot.npy')[0].astype(float)),(10,weights(0)),(10,weights(4))]:
        p=directions(5580015,4,n)
        t=time.perf_counter()
        a=solve(w,n,p,12)
        print('pilot',n,(time.perf_counter()-t)/len(p),dict(zip(fields,a.mean(0).tolist())))
        alt=solve(w,n,p,18,1)
        print('alt',alt[:,0]-a[:,0], 'mass',alt[:,11]-1)

lib.angular.argtypes=[ct.c_int,arr,arr,arr]
lib.angular.restype=None

def angular(w,t):
    t=np.ascontiguousarray(t,dtype=float)
    out=np.empty((len(t),2))
    lib.angular(len(t),w,t,out)
    assert (out[:,0]>=-1e-10).all() and (out[:,0]<=1+1e-10).all()
    return out

def angle_pilot():
    rng=np.random.default_rng(5580002)
    for w in (np.zeros(36),rng.normal(size=36),np.load(TMP/'pilot.npy')[0].astype(float)):
        top=solve(w,4,[1,-1],k=17)
        exact=top[:,0].mean()
        t=time.perf_counter()
        a=angular(w,(np.arange(8192)+.5)*(2*pi/8192))
        print('angular 8192',time.perf_counter()-t,'cost',a[:,1].mean(),'range',a[:,0].min(),a[:,0].max(),'full',exact,'diff',a[:,0].mean()-exact)
        print('shifted errs',[np.mean((a[:,0].reshape(-1,s).mean(0)-exact)**2)**.5 for s in [2048,512,128,32,8,2,1]])
        assert abs(a[:,0].mean()-exact)<.0005

if __name__=='__main__':
    np.set_printoptions(precision=12,linewidth=170)
    globals()[sys.argv[1]](*sys.argv[2:])
