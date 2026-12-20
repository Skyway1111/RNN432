"""Fresh test: beat any unweighted hit count under an explicit denominator cap."""
import ctypes as ct
from fractions import Fraction as F
import sys
import time
import numpy as np
from panel import D,TMP,P4,SETUP,save,solve
from breakpoint import best_gap,boundary

def cohort():
    for d,m,key,source in [(4,16,5583500,'learners'),(8,4,5583600,'extra4')]:
        base=np.load(D/(source+'.npy')).astype(float)
        for b in range(m):
            for j in range(2):
                w=base[b]+.05*np.random.default_rng([key+b,j]).normal(size=base.shape[1])
                yield d,b,j,w

def predict():
    preds=[]
    for d,b,j,w in cohort():
        row=[]
        for k in (16,22):
            v=solve(w,4,P4,k)
            row.append([v[:,0].mean(),v[:,1].sum()+SETUP,*v[:,3:5].sum(0)])
        preds.append(row)
    save('fresh',preds)

def certify(mode='all'):
    import cert
    lib=ct.CDLL(str(TMP/'high.so'))
    lib.certify.argtypes=cert.lib.certify.argtypes
    lib.certify.restype=None
    cert.lib=lib
    if mode=='pilot':
        l,h,line,_=cert.cert(np.zeros(36))
        print('K24 null',line)
        assert l<=F(1,4)<=h
        return
    t=time.perf_counter()
    out=[]
    for d,b,j,w in cohort():
        l,h,line,_=cert.cert(w)
        out.append(f'{d} {b} {j} {line}\n')
        if j:print('certified',d,b,'wall',time.perf_counter()-t)
    path=D/'fresh.txt'
    if path.exists():assert path.read_text().splitlines(True)==out
    else:path.write_text(''.join(out))

def neighbors(x,m):
    # Produce a verifiable adjacent Farey pair; the gap admits no denominator <= m.
    a,b,c,d=0,1,1,0
    s,t=x.numerator,x.denominator
    while b+s//t*d<=m:
        z=s//t
        a,c=c,a+z*c
        b,d=d,b+z*d
        s,t=t,s-z*t
        assert t
    z=(m-b)//d
    l,h=sorted([F(c,d),F(a+z*c,b+z*d)])
    assert l<x<h and h.numerator*l.denominator-l.numerator*h.denominator==1
    assert max(l.denominator,h.denominator)<=m<l.denominator+h.denominator
    return l,h

def audit(enumerate_all='yes'):
    rows=np.load(D/'fresh.npy')
    lines=(D/'fresh.txt').read_text().splitlines()
    assert rows.shape==(len(lines),2,4)
    results=[]
    for i,(d,b,j,w) in enumerate(cohort()):
        u,v,t,a,c,bits,leaves,wins,edges=map(int,lines[i].split())
        assert (u,v,t)==(d,b,j)
        den=1<<bits
        l,h=F(a,den),F(c,den)
        mid=(l+h)/2
        assert 0<=l<=h<=1
        for r,(k,mul) in enumerate([(16,1),(22,5)]):
            y,cost,nw,ny=rows[i,r]
            assert nw==leaves and ny==wins
            e=max(abs(F(y)-l),abs(F(y)-h))
            cap=int(cost*mul//(4*d*(d+2)-d*d))
            low,high=neighbors(mid,cap)
            gap=max(F(0),min(l-low,high-h))
            assert gap==best_gap(l,h,cap)
            if enumerate_all=='yes':
                # Test each possible denominator using only integer comparisons.
                ln,ld=low.numerator,low.denominator
                hn,hd=high.numerator,high.denominator
                for q in range(1,cap+1):
                    assert (q*ln//ld+1)*hd>=hn*q
            z=boundary(l,h,e,cap)
            assert (gap>e)==(z>=cap)
            results.append([d,b,j,k,cap,cost,float(e),float(gap),float(h-l),z,float(gap>e),
                            low.numerator,low.denominator,high.numerator,high.denominator])
    result=np.array(results)
    save('bounds',result)
    for k in (16,22):
        z=result[result[:,3]==k]
        print('fresh degree',k,'strict',int(z[:,10].sum()),'/',len(z),'max solver error upper',z[:,6].max(),
              'min point gap lower',z[:,7].min(),'max bracket width',z[:,8].max())
        print('denominators up to caps checked',int(z[:,4].sum()),
              'strict-count threshold/allowance min median max',np.quantile(z[:,9]/z[:,4],[0,.5,1]))
        for d in (4,8):
            q=z[z[:,0]==d]
            print('width',d,'strict',int(q[:,10].sum()),'/',len(q),'mean MAC, mean cap, upper MSE ratio',
                  q[:,5].mean(),q[:,4].mean(),np.mean(q[:,6]**2)/np.mean(q[:,7]**2))
        i=np.argmin(z[:,9]/z[:,4])
        print('weakest [d,b,j,k,cap,MAC,error upper,point lower,width,threshold,strict,p,q,r,s]',z[i])
        print('failed or inconclusive',z[z[:,10]==0])

if __name__=='__main__':
    np.set_printoptions(precision=13,linewidth=180)
    globals()[sys.argv[1]](*sys.argv[2:])
