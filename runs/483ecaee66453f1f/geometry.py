"""Decision regions on each ray X=±1. Signs and breakpoints use exact dyadic weights."""
from fractions import Fraction
from math import atan, inf, tau

import numpy as np


def regions(w,p):
    ratios=[float(x).as_integer_ratio() for x in w]
    z=max(d for _,d in ratios)
    a,b,c,k,l,j,d,e=[n*(z//q) for n,q in ratios]
    intervals=[]
    for x in (-1,1):
        h=max(x*a,0)
        r=max(x*b,0)
        lines=[(a*z,l*h+j*r,d),(b*z,c*h+k*r,e)]
        cuts=sorted({Fraction(x),*(Fraction(-t,s) for s,t,_ in lines if s)})
        pieces=[]
        for left,right in zip([-inf,*cuts],[*cuts,inf]):
            y=right-1 if left==-inf else left+1 if right==inf else (left+right)/2
            label=int(p*(y-x)<0)
            u=v=0
            for s,t,q in lines:
                if s*y.numerator+t*y.denominator>0:
                    u+=p*q*s
                    v+=p*q*t
            if u and left<(root:=Fraction(-v,u))<right:
                pieces.append((root,label,-1 if u>0 else 1))
                pieces.append((right,label,1 if u>0 else -1))
            else:
                margin=u*y.numerator+v*y.denominator
                pieces.append((right,label,int(margin>0)-int(margin<0)))
        intervals.append(pieces)
    return intervals


def support(r):
    signs={a for side in r for _,_,a in side}
    return int(-1 in signs)+2*int(1 in signs)


def mass(r):
    weights=np.zeros((2,3))
    for side in r:
        angle=atan(-inf)
        for right,label,a in side:
            end=atan(right)
            weights[label,a+1]+=(end-angle)/tau
            angle=end
    return weights


def transitions(r,s):
    weights=np.zeros((2,3,3))
    for one,two in zip(r,s):
        i=j=0
        angle=atan(-inf)
        while i<len(one):
            hi,y,a=one[i]
            hj,z,b=two[j]
            assert y==z
            end=atan(min(hi,hj))
            weights[y,a+1,b+1]+=(end-angle)/tau
            angle=end
            i+=int(hi<=hj)
            j+=int(hj<=hi)
    return weights


def summary(r):
    m=mass(r)
    strict=m[0,0]+m[1,2]
    return np.array([support(r)==3,strict+m[0,1],strict+m[1,1],strict,
                     m[:,1].sum(),m[0,2]+m[1,0],m[0,0],m[1,2],support(r)])


def changes(one,two):
    # Transitions from one to two by actual label. For both tie conventions.
    w=transitions(one,two)
    strict_reversal=w[:,0,2].sum()+w[:,2,0].sum()
    resolved=w[:,1,[0,2]].sum()
    created=w[:,[0,2],1].sum()
    scores=[strict_reversal,resolved,created]
    for rule in (0,1):
        choose=[0,rule,1]
        repairs=damage=0.
        for i in range(3):
            for j in range(3):
                if choose[i]!=choose[j]:
                    repairs+=w[choose[j],i,j]
                    damage+=w[choose[i],i,j]
        scores.extend((repairs+damage,repairs,damage))
    return np.array(scores)
