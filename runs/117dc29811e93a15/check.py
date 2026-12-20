"""Short independent replay, including a covariance counterexample and exact enclosures."""
from fractions import Fraction
import numpy as np
from study import D,solve
from panel import P4,K,SETUP,four,ten,prefixes
from claims import cohort,neighbors
from cert import cert
from higher import recursive,extra
from lower import permuted

def counter():
    # At t=4 state is (x4+, x3+). Logits have identical distributions in both nets.
    for lag,truth in [(0,Fraction(5,16)),(1,Fraction(1,4))]:
        out=np.zeros((4,2))
        out[3,lag]=1
        w=np.r_[1.,0.,0.,0.,1.,0.,out.ravel()]
        l,h,_,_=cert(w)
        p=solve(w,4,P4)[:,0].mean()
        print('covariance counterexample lag',lag,'exact',truth,'solver',p,'bracket',float(l),float(h))
        assert l<=truth<=h and abs(float(truth)-p)<1e-8

def quick():
    counter()
    p=np.load(D/'p4.npy')
    for b,j in [(0,4),(7,3),(12,7)]:
        w=four(b,j)
        a=solve(w,4,P4,K)
        np.testing.assert_array_equal(a,p[b,j])
        z=recursive(w,4,16,1)
        assert abs(z[0]-a[:,0].mean())<1e-8 and abs(z[8]-1)<1e-11
    print('three n4 binary replays. Alternate orthant-pole integration and mass pass')
    w=four(7,3)
    l,h,line,counts=cert(w)
    assert (D/'certificate4.txt').read_text().splitlines()[7*8+3]==f'7 3 {line}'
    print('GMP adverse case',float(l),float(h),counts)
    v=np.load(D/'stable5.npy')
    a=recursive(extra(5,2,0),5,12)
    np.testing.assert_array_equal(a,v[10])
    print('five-input replay',a[0],a[1])
    p=prefixes(1)
    xp=permuted(p,1,5)
    z=solve(ten(1),10,[p[119],xp[119]],18,1)
    orig=np.load(D/'p10.npy')[1,119,0]
    other=np.load(D/'pairs.npy')[1,0,119,0]
    np.testing.assert_allclose(z[:,0],[orig,other],rtol=0,atol=1e-8)
    print('same-label n10 pair replay',z[:,0])
    f=np.load(D/'fresh.npy')
    saved=np.load(D/'bounds.npy')
    lines=(D/'fresh.txt').read_text().splitlines()
    for i,(d,b,j,w) in enumerate(cohort()):
        d0,b0,j0,l,h,e,*_=map(int,lines[i].split())
        assert (d0,b0,j0)==(d,b,j)
        l,h=Fraction(l,1<<e),Fraction(h,1<<e)
        for r,(k,mul) in enumerate(((16,1),(22,5))):
            a=solve(w,4,P4,k)
            y,c=f[i,r,:2]
            assert a[:,0].mean()==y and a[:,1].sum()+SETUP==c
            cap=int(c*mul//(4*d*(d+2)-d*d))
            lower,upper=neighbors((l+h)/2,cap)
            assert max(abs(l-Fraction(y)),abs(h-Fraction(y)))<min(l-lower,upper-h)
            assert cap==saved[2*i+r,4]
    print('fresh 40 × 2 forecasts and exact Farey inequalities replayed')

if __name__=='__main__':quick()
