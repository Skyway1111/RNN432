"""Cross-checks at longer training or more inputs, off the primary panel."""
import time
import sys
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from panel import P4,SETUP,save,rescale,quadrature,four
from study import D,solve,direct
from higher import recursive,extra

def points(w,n,count,key):
    ndraw=1<<int(count-1).bit_length()
    m=min(ndraw,65536)
    engine=qmc.Sobol(n,bits=52,rng=np.random.default_rng(key))
    total=0
    for _ in range(ndraw//m):
        x=ndtri(engine.random(m))
        total+=direct(w,n,x).sum()
    return total/ndraw,ndraw

def two(w,count):
    # Prefix angle a integrates all n5 inputs with an independent 4D conditional solver.
    # The conditional radial density is linear in r, so the flux polynomial is constant.
    angle=(np.arange(count)+.5)*(2*np.pi/count)
    pre=np.stack([np.cos(angle),np.sin(angle)],axis=1)
    y=solve(w,5,pre,0)
    return y[:,0].mean(), y[:,1].sum()+32*count

def refine():
    v=np.load(D/'v4.npy')
    p=np.load(D/'p4.npy')[:,:,:,0].mean(2)
    rows=[]
    # Refine every case with an independent angle mismatch above 1e-8.
    idx=np.argwhere(abs(v[:,:,6]-p)>1e-8)
    print('angle refinement n4 count >1e-8',len(idx))
    for b,j in idx:
        r,c=quadrature(four(b,j),65536)
        print(b,j,'before, after, MAC',v[b,j,6]-p[b,j],r-p[b,j],c)
        rows.append([b,j,r,c])
    save('refine',rows)

def stress(fast=False):
    for n in (4,5):
        d=8 if n==4 else 4
        p=np.load(D/('plus4.npy' if n==4 else 'stable5.npy'))
        extra_rows=[]
        for i,a in enumerate(p):
            b,j=divmod(i,5)
            t=time.perf_counter()
            w=extra(n,b,j)
            work=SETUP+a[n-3]
            count=int(np.ceil(work/(n*d*(d+2)-d*d)))
            q,draws=points(w,n,4096 if fast else count,[5589100+n,b,j])
            w2=rescale(w,n,d,[5589200+n,b,j])
            ref=recursive(w2,n,16,1 if j==0 else 0,tol=5e-15)
            if n==4:
                z=solve(w,n,P4,18,1)
                alt,c=z[:,0].mean(),z[:,1].sum()
            else:
                alt,c=two(w,32 if fast else 4096)
            print('extra',n,b,j,'p',a[0],'qmc↑ p err n',q,q-a[0],draws,
                  'check diff',alt-a[0],ref[0]-a[0],'mass',ref[8],'wall',round(time.perf_counter()-t,3))
            extra_rows.append(np.r_[q,draws,alt,c,ref])
            if fast:break
        if not fast:save('external'+str(n),extra_rows)

def tables():
    for n in (4,5):
        p=np.load(D/('plus4.npy' if n==4 else 'stable5.npy'))
        v=np.load(D/f'external{n}.npy')
        y=p[:,0]
        cost=p[:,n-3]+SETUP
        d=8 if n==4 else 4
        print('extra n d',n,d,'min/mean/max p',y.min(),y.mean(),y.max(),'clean',y[::5])
        print('work/regions/winners/edges, average QMC allowance',cost.mean(),p[:,3].mean(),p[:,4].mean(),p[:,6 if n==4 else 9].mean(),v[:,1].mean())
        print('max K16 recursive + gauge discrepancy + mass, independent check, max real-arithmetic bound')
        print(abs(v[:,4]-y).max(),abs(v[::5,12]-1).max(),abs(v[:,2]-y).max(),
              p[:,1].max() if n==5 else 9.3581e-9)
        print('RMSE nominal iid, QMC↑, independent, alternate recursive; all-point numerator vs Sobol MSE')
        risk=np.mean((y-v[:,0])**2)
        print(np.sqrt(np.mean(y*(1-y)/(cost//(n*d*(d+2))))),np.sqrt(risk),
              np.sqrt(np.mean((v[:,2]-y)**2)),np.sqrt(np.mean((v[:,4]-y)**2)),
              np.mean((v[:,2]-y)**2)/risk)
        for b in range(4):
            ix=slice(5*b,5*b+5)
            print('base',b,*[float(z) for z in (cost[ix].mean(),np.sqrt(np.mean((v[ix,0]-y[ix])**2)),abs(v[ix,2]-y[ix]).max(),abs(v[ix,4]-y[ix]).max())])

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
