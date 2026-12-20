"""Approximation error versus polynomial degree and the best unweighted hit count."""
from fractions import Fraction as F
import sys
import numpy as np
from panel import D,P4,K,SETUP,four,solve,save
from higher import extra
from study import flux

DEGREES=(0,2,4,6,8,10,12,14,16,18,22)

def best_gap(lo,hi,limit):
    mid=(lo+hi)/2
    nearest=mid.limit_denominator(limit)
    return max(F(0),abs(mid-nearest)-(hi-lo)/2)

def boundary(lo,hi,error,limit):
    # Largest N for which every denominator <=N loses to the calculation.
    low=0;high=limit
    while best_gap(lo,hi,high)>error:low,high=high,2*high
    while low+1<high:
        j=(low+high)//2
        if best_gap(lo,hi,j)>error:low=j
        else:high=j
    return low

def cases(d):
    for row in (D/f'certificate{d}.txt').read_text().splitlines():
        b,j,l,h,bits,*_=map(int,row.split())
        yield b,j,F(l,1<<bits),F(h,1<<bits)

def measure():
    for d in (4,8):
        out=[]
        for b,j,l,h in cases(d):
            w=four(b,j) if d==4 else extra(4,b,j)
            rows=[]
            for k in DEGREES:
                r=solve(w,4,P4,k)
                y=F(r[:,0].mean())
                c=int(SETUP+r[:,1].sum())
                m=c//(4*d*(d+2)-d*d)
                e=max(abs(y-l),abs(y-h))
                rows.append([float(y),c,m,float(e),float(best_gap(l,h,m)),boundary(l,h,e,m) if k in (12,18,22) else 0])
            out.append(rows)
        save('degree'+str(d),out)

def tables():
    for d in (4,8):
        a=np.load(D/f'degree{d}.npy')
        print('n4 d',d,'degree, mean MAC M, max truncation, max true absolute error upper, RMS upper, all-denominator strict wins, point RMS lower, MSE ratio upper')
        for k,rows in zip(DEGREES,a.transpose(1,0,2)):
            _,c,m,e,g,z=rows.T
            print(k,*[f'{v:.8g}' for v in (c.mean()*1e-6,flux(4,k)[1],e.max(),np.mean(e*e)**.5,
                  (g>e).sum(),np.mean(g*g)**.5,np.mean(e*e)/np.mean(g*g))])
            if k in (12,18,22):
                print('max guaranteed denominator / MAC allowance min, median, max',np.quantile(z/m,[0,.5,1]))
        p0=a[:,0,0]
        j=np.argmax(np.abs(p0-a[:,-1,0]))
        print('degree-zero counterexample (b,j)',list(cases(d))[j][:2],p0[j],a[j,-1,0])
        # Exact check of the rational obstruction, including the worst case.
        k=DEGREES.index(18)
        i=np.argmin(a[:,k,5]/a[:,k,2])
        b,j,l,h=list(cases(d))[i]
        m=int(a[i,k,2])
        x=(l+h)/2
        best=x.limit_denominator(m)
        assert best_gap(l,h,m)==max(F(0),abs(x-best)-(h-l)/2)
        # Verify both neighbors have determinant one and denominators summing above the cap.
        u0,v0,u1,v1=0,1,1,0
        s,t=x.numerator,x.denominator
        while v0+s//t*v1<=m:
            z=s//t
            u0,u1=u1,u0+z*u1
            v0,v1=v1,v0+z*v1
            s,t=t,s-z*t
        z=(m-v0)//v1
        lo,hi=sorted([F(u1,v1),F(u0+z*u1,v0+z*v1)])
        assert lo<x<hi and best in (lo,hi)
        assert hi.numerator*lo.denominator-lo.numerator*hi.denominator==1
        assert lo.denominator+hi.denominator>m
        print('weakest case d,b,j,allowed,neighbors,estimator upper, count lower',d,b,j,m,lo,hi,a[i,k,3],a[i,k,4])

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
