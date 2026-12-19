"""Integer gate and logit roots, angular masses and paired responses to the same examples."""
from fractions import Fraction
from math import atan, inf, pi
from itertools import pairwise

import numpy as np


def ints(w):
    parts=[float(f).as_integer_ratio() for f in w]
    scale=max(q for _,q in parts)
    return scale,[i*(scale//q) for i,q in parts]


def support(w):
    # At each gate knot, at y=0 and on the two vertical rays. No ratio rounding.
    _,(a,b,r,u,c,h,f,g,m,n)=ints(w)
    def z(x,y):
        return (m-f)*max(x,0)+(n-g)*max(y,0)
    signs=[z(a,b),z(-a,-b)]
    for s in (-1,1):
        x,y=max(s*a,0),max(s*b,0)
        j,k=r*x+u*y,c*x+h*y
        signs.append(z(j,k))
        if a: signs.append(z(0,(a*k-b*j)*(1 if a>0 else -1)))
        if b: signs.append(z((b*j-a*k)*(1 if b>0 else -1),0))
    return int(min(signs)<0)-int(max(signs)>0) if any(signs) else 2


def inside(lo,hi):
    if lo==-inf: return hi-1
    if hi==inf: return lo+1
    return (lo+hi)/2


def geometry(w):
    """List of (right end in cumulative mass, sign, target), then support and decision summaries."""
    scale,(a,b,r,u,c,h,f,g,m,n)=ints(w)
    d,e=m-f,n-g
    rows=[]
    both=set()
    mass=[0.]*6
    left=0.
    for s in (-1,1):
        x,y=max(s*a,0),max(s*b,0)
        P,Q=r*x+u*y,c*x+h*y
        A,B=a*scale,b*scale
        roots={-inf,inf,Fraction(s)}
        if A: roots.add(Fraction(-P,A))
        if B: roots.add(Fraction(-Q,B))
        for lo,hi in pairwise(sorted(roots)):
            center=inside(lo,hi)
            i=d if P*center.denominator+A*center.numerator>0 else 0
            k=e if Q*center.denominator+B*center.numerator>0 else 0
            slope,intercept=i*A+k*B,i*P+k*Q
            target=int(center<s)
            if slope and lo<(cross:=Fraction(-intercept,slope))<hi:
                boundaries=((cross,-1 if slope>0 else 1),(hi,1 if slope>0 else -1))
            else:
                val=slope*center.numerator+intercept*center.denominator
                boundaries=((hi,int(val>0)-int(val<0)),)
            for boundary,sign in boundaries:
                right=(.25 if s<0 else .75)+atan(boundary)/(2*pi)
                if sign: both.add(sign)
                mass[3*target+sign+1]+=right-left
                rows.append((right,sign,target))
                left=right
    tag=int(-1 in both)-int(1 in both) if both else 2
    assert tag==support(w) and abs(sum(mass[:3])-.5)<2e-14
    return rows,np.array([tag,mass[1]+mass[4],mass[0]+mass[1]+mass[5],mass[0]+mass[4]+mass[5],
                          mass[0]+mass[5],mass[2]+mass[3],*mass])


def paired_mass(a,b):
    """Target, response of first network, response of second network. Response order 0, tie, 1."""
    hits=np.zeros((2,3,3))
    i=j=0
    left=0.
    while i<len(a) and j<len(b):
        x,s,l=a[i];y,t,r=b[j]
        right=min(x,y)
        assert l==r or right-left<2e-14
        hits[l,s+1,t+1]+=right-left
        i+=x<=y
        j+=y<=x
        left=right
    assert abs(left-1)<2e-14
    return hits


def compare(a,b):
    q=paired_mass(a,b)
    # First minus second. Include mass with opposite strict winners irrespective of tie handling.
    win=q[0,:2,2].sum()+q[1,2,:2].sum()
    lose=q[0,2,:2].sum()+q[1,:2,2].sum()
    strict=q[:,0,2].sum()+q[:,2,0].sum()
    flip=q[:,0,1:].sum()+q[:,1:,0].sum()
    return np.array([win+lose,win,lose,strict,flip,1-np.trace(q.sum(0))])
