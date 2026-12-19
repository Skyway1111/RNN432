"""Exact dyadic support and Gaussian masses on the two half planes."""
from fractions import Fraction
from itertools import pairwise
from math import atan, inf, tau
from functools import cache
import numpy as np

from sim import support


def regions(w):
    ratios=[float(v).as_integer_ratio() for v in w]
    den=max(q for _,q in ratios)
    a,b,r,s,u,v,f,h,g,k=[n*(den//q) for n,q in ratios]
    seq=[]
    for x,offset in [(-1,.25),(1,.75)]:
        p,q=max(0,a*x),max(0,b*x)
        lines=[(r*p+s*q,a*den,g-f),(u*p+v*q,b*den,k-h)]
        cuts=sorted({-inf,inf,Fraction(x),*(Fraction(-d,c) for d,c,_ in lines if c)})
        for left,right in pairwise(cuts):
            t=right-1 if left==-inf else left+1 if right==inf else (left+right)/2
            n,m=t.numerator,t.denominator
            label=int(n<x*m)
            h0=h1=0
            for d,c,o in lines:
                if d*m+c*n>0: h0+=o*d; h1+=o*c
            if h1 and left<(root:=Fraction(-h0,h1))<right:
                seq.append((offset+atan(root)/tau,label,0 if h1>0 else 2))
                choice=2 if h1>0 else 0
            else:
                z=h0*m+h1*n
                choice=1+(z>0)-(z<0)
            seq.append((offset+atan(right)/tau,label,choice))
    mask={c for _,_,c in seq}
    assert int(0 in mask)+2*int(2 in mask)==support(w)
    return seq


def aligned(*args):
    indices=[0]*len(args)
    lo=0.
    while lo<1:
        part=[seq[i] for seq,i in zip(args,indices)]
        hi=min(p[0] for p in part)
        label=part[0][1]
        if hi>lo:
            assert all(p[1]==label for p in part)
            yield hi-lo,label,[p[2] for p in part]
        for j,p in enumerate(part):
            if p[0]==hi: indices[j]+=1
        lo=hi


def mass(reg):
    m=np.zeros((2,3))
    lo=0.
    for hi,label,c in reg:
        m[label,c]+=hi-lo
        lo=hi
    assert abs(m[0].sum()-.5)<1.e-13 and abs(m[1].sum()-.5)<1.e-13
    return m


def joint(r,s):
    m=np.zeros((2,3,3))
    for p,label,(i,j) in aligned(r,s):
        m[label,i,j]+=p
    return m


def compare(values):
    # axis order label, Same, Cross, with 0/1/2 denoting strict 0/tie/strict 1.
    label,i,j=np.indices((2,3,3))
    total=lambda mask:(values*mask).sum(axis=(-3,-2,-1))
    opp=abs(i-j)==2
    first=(i==2)!=(j==2)
    other=(i>0)!=(j>0)
    fix=(i==2)==label
    benefit=fix.astype(int)-((j==2)==label)
    return dict(changed0=total(first),changed1=total(other),opposite=total(opp),
                strictRepair=total(opp&fix),strictDamage=total(opp&~fix),
                resolved=total((j==1)&(i!=1)),created=total((i==1)&(j!=1)),
                fromStrict=total(opp*benefit),fromResolve=total((j==1)*benefit),
                fromCreate=total((i==1)*benefit))


def measures(m):
    c0=m[...,0,0]
    c1=m[...,1,2]
    return dict(correct=c0+c1,c0=c0,c1=c1,wrong=m[...,0,2]+m[...,1,0],
                tie=m[...,0,1]+m[...,1,1],acc0=c0+c1+m[...,0,1],acc1=c0+c1+m[...,1,1],
                useful=(np.minimum(c0,c1)>.1).astype(float))


def quadrants(w):
    rows=[]
    for row in w:
        r=[regions(a) for a in row]
        m=np.array([mass(x) for x in r])
        ja=(joint(r[0],r[1])+joint(r[3],r[2]))/2
        jb=(joint(r[0],r[2])+joint(r[3],r[1]))/2
        rows.append((m,ja,jb))
    m,ja,jb=map(np.stack,zip(*rows))
    return measures(m),compare(ja),compare(jb)


@cache
def template(side):
    if side==3: return [(.125,1,2),(.5,0,0),(.875,1,2),(1.,0,0)]
    if side==0: return [(.125,1,1),(.5,0,1),(.875,1,1),(1.,0,1)]
    p=1 if side==1 else -1
    return regions(np.array([p,0,-1,0,0,0,0,0,-p,0],float))


def quality(truth,predicted):
    value=np.zeros(9)
    for a,b in [(0,1),(3,2)]:
        for m,y,(s,t,r,q) in aligned(truth[a],truth[b],predicted[a],predicted[b]):
            A,B,R,Q=[z==2 for z in (s,t,r,q)]
            value+=m*np.array([((A==R)+(B==Q))/2,((s==r)+(t==q))/2,A!=B,R!=Q,
                               (A!=B)&(R!=Q),(A!=B)&(R!=Q)&(A==R),
                               (s==2*y)-(t==2*y),(r==2*y)-(q==2*y),
                               ((s!=1 and t!=1) and s!=t)])
    return value/2


def answer_quality(weights,forecasts,native):
    result=[]
    for real,pred,raw in zip(weights,forecasts,native):
        truth=[regions(x) for x in real]
        choices=[[regions(x) for x in pred],[template(support(x)) for x in pred],
                 [regions(raw)]*4]
        result.append([quality(truth,v) for v in choices])
    return np.stack(result)


def check(weights):
    from az.tiny import unpack
    from experiments.tiny_sectors import sectors
    worst=0.
    for w in weights:
        a=regions(w)
        m=mass(a)
        other=np.zeros((2,3))
        signs=set()
        for prob,z,label in sectors(unpack(w)):
            other[label,z+1]+=prob
            signs.add(z)
        assert support(w)==int(-1 in signs)+2*int(1 in signs)
        worst=max(worst,abs(m-other).max())
    print('rational sectors vs stock, n, peak mass error',len(weights),worst)
    assert worst<1.e-13
