"""Exploratory extension to higher dimensions and independent checks."""
from fractions import Fraction as F
from functools import cache
import ctypes as ct
import sys
import time
import numpy as np
from study import D,TMP,arr,solve,direct
from panel import four,P4,rescale,save

lib=ct.CDLL(str(TMP/'rec.so'))
lib.recursive.argtypes=[ct.c_int]*3+[arr]*3+[ct.c_int,ct.c_int,ct.c_double,arr]
lib.recursive.restype=None

@cache
def coeff(n,k):
    # Every orthant's pole has dot product >=1/sqrt(n)>1/3 with every vertex.
    prev=[1]+[0]*(k+1)
    cur=[-2,3]+[0]*k
    for _ in range(k):
        prev,cur=cur,[6*(cur[j-1] if j else 0)-4*x-y for j,(x,y) in enumerate(zip(cur,prev))]
    co=np.zeros((n+1,k+1)); eps=np.zeros(n+1)
    for m in range(4,n+1):
        mu=[F(1),F(0)]
        for j in range(2,k+2):mu.append(mu[j-2]*F(j-1,m+j-2))
        den=sum(a*b for a,b in zip(cur,mu))
        eps[m]=float(abs(1/den))
        h=[-a/den for a in cur]
        h[0]+=1
        a=[F(0)]*(k+3)
        for j in range(k+1,0,-1):
            a[j-1]=(h[j]+(j+1)*a[j+1])/(j+m-2)
        assert -a[1]==h[0]
        co[m]=a[:k+1]
    return co,eps

def recursive(w,n,k=10,audit=0,only=-1,tol=2e-14):
    d=round((np.sqrt((n+1)**2+4*w.size)-n-1)/2)
    assert w.size==d*(n+d+1)
    co,eps=coeff(n,k)
    out=np.empty(15)
    lib.recursive(n,d,k,np.ascontiguousarray(w,dtype=float),co,eps,audit,only,tol,out)
    assert np.isfinite(out).all()
    return out

def check():
    from controls import sobol
    rng=np.random.default_rng(5589000)
    print('per-step bounds',[(k,coeff(6,k)[1][4:]) for k in (6,8,10,12,16)])
    for n,d in [(3,4),(4,4),(5,3),(6,2)]:
        w=rng.normal(size=d*(n+d+1))
        t=time.perf_counter()
        r=recursive(w,n,audit=1)
        print('n,d',n,d,'sec',time.perf_counter()-t,'stats',r)
        assert abs(r[8]-1)<2e-8
        a=recursive(np.zeros_like(w),n)
        print('null',a[0]-1/n,a[1])
        assert abs(a[0]-1/n)<2e-8
        x=sobol([5589001,n],n,131072)
        y=direct(w,n,x).mean()
        print('QMC',y,y-r[0])
        assert abs(y-r[0])<.005
        if n==4:
            z=solve(w,4,P4,18)
            print('sphere difference',r[0]-z[:,0].mean())
            assert abs(r[0]-z[:,0].mean())<1e-8

def n3():
    from az.median import integrate
    ws=[]
    with np.load('data/small.npz') as z:
        for b in range(5):
            for t in [0,2**24,2**30]:
                ws.append(np.concatenate([z[f's{b}.{t}.{k}'].ravel() for k in ('Wi','Wh','Wo')]))
    ws=np.array(ws)
    a=integrate(ws).accuracy[:,0]
    r=np.array([recursive(w,3,1,1) for w in ws])
    print('15 archived n3 × width4, original vs recursive, mass, MAC')
    print(np.c_[a,r[:,[0,8,2]]])
    print('max |difference|',max(abs(a-r[:,0])))
    np.testing.assert_allclose(a,r[:,0],rtol=0,atol=1e-10)

def extra(n,b,j):
    w=np.load(D/f'extra{n}.npy')[b].astype(float)
    if j==0:return w
    return w+.05*np.random.default_rng([5583100+100*(n-4)+b,j-1]).normal(size=w.size)

def ahead():
    rows=[]
    for n in [4,5]:
        panel=[]
        for b in range(4):
            for j in range(5):
                w=extra(n,b,j)
                if n==4:
                    a=solve(w,n,P4,12)
                    panel.append(np.r_[a[:,0].mean(),a[:,1:].sum(0)])
                else:panel.append(recursive(w,n,12,4))
            print('frozen',n,b)
        rows.append(panel)
    for n,a in zip([4,5],rows):save(f'plus{n}',a)
    stable=np.array([recursive(extra(5,b,j),5,12) for b in range(4) for j in range(5)])
    print('n5 maximum change after stable arc',abs(stable[:,0]-np.array(rows[1])[:,0]).max())
    save('stable5',stable)

def repeat4():
    p=np.load(D/'p4.npy')
    ref=np.load(D/'v4.npy')[:,:,:2].mean(-1)
    old=np.array([[recursive(four(b,j),4,12,4) for j in range(8)] for b in range(16)])
    print('old arc max discrepancy',abs(old[:,:,0]-ref).max())
    save('rec4',old)
    vals=np.array([[recursive(four(b,j),4,12,0) for j in range(8)] for b in range(16)])
    print('independent uniform orthant pole n4 discrepancy, bound, MAC ratio')
    print(np.max(abs(ref-vals[:,:,0])),np.max(vals[:,:,1]),np.mean(vals[:,:,2]/p[:,:,:,1].sum(2)))
    save('stable4',vals)

if __name__=='__main__':
    np.set_printoptions(precision=12,linewidth=180)
    globals()[sys.argv[1]](*sys.argv[2:])
