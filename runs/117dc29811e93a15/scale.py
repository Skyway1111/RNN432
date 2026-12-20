"""Exploratory increase in width or length, measured against full-input hits."""
import time
import sys
import numpy as np
from higher import recursive
from stress import points
from panel import D,rescale,save,SETUP

def cohort(n):return np.load(D/f'scale{n}.npy').astype(float)

def pilot():
    for n in [5,6]:
        w=cohort(n)[0]
        t=time.perf_counter()
        a=recursive(w,n,12,only=0)
        print('single orthant',n,'seconds',time.perf_counter()-t,'charge',a[2],'leaves',a[3])
        t=time.perf_counter()
        points(w,n,2**18,[5589400,n])
        print('points seconds',time.perf_counter()-t)

def forecast(n):
    n=int(n)
    out=[]
    for i,w in enumerate(cohort(n)):
        t=time.perf_counter()
        a=recursive(w,n,12)
        out.append(a)
        print('frozen',n,i,'wall',time.perf_counter()-t,'cost',a[2],'leaves',a[3])
    save('large'+str(n),out)

def verify(n):
    n=int(n)
    d=8 if n==5 else 4
    data=np.load(D/f'large{n}.npy')
    out=[]
    for b,(w,a) in enumerate(zip(cohort(n),data)):
        t=time.perf_counter()
        r=recursive(rescale(w,n,d,[5589410+n,b]),n,16,tol=5e-15)
        print('higher rescaled',n,b,'p',a[0],'bound',a[1],'diff',r[0]-a[0],'wall',time.perf_counter()-t)
        count=int(np.ceil((a[2]+SETUP)/(n*d*(d+2)-d*d)))
        q,draws=points(w,n,count,[5589420+n,b])
        print('rounded up QMC',draws,q,'error',q-a[0],'wall-total',time.perf_counter()-t)
        out.append(np.r_[q,draws,r])
    save('largecheck'+str(n),out)

def closure():
    for n in (5,6):
        a=np.load(D/f'large{n}.npy')
        for b,w in enumerate(cohort(n)):
            t=time.perf_counter()
            z=recursive(w,n,12,audit=1)
            np.testing.assert_array_equal(z[[0,1,3,4,5,6,7]],a[b,[0,1,3,4,5,6,7]])
            print('partition area',n,b,z[8],'negative',z[6],'degenerate',z[7],
                  'elapsed',time.perf_counter()-t)
            assert abs(z[8]-1)<1e-9

def tables():
    for n in (5,6):
        p=np.load(D/f'large{n}.npy')
        v=np.load(D/f'largecheck{n}.npy')
        d=8 if n==5 else 4
        y=p[:,0]
        c=p[:,2]+SETUP
        print('n d',n,d,'all clean p',y)
        print('mean MAC, leaves, wins, evaluated arcs, memo hits, nominal iid, rounded-up Sobol RMS, K16 difference RMS and max, max real-arithmetic bound')
        print(*[f'{a:.9g}' for a in (c.mean(),*p[:,[3,4,9,14]].mean(0), np.sqrt(np.mean(y*(1-y)/(c//(n*d*(d+2))))),
              np.sqrt(np.mean((v[:,0]-y)**2)),np.sqrt(np.mean((v[:,2]-y)**2)),np.max(abs(v[:,2]-y)),np.max(p[:,1]))])

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
