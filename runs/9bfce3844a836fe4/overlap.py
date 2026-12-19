"""Post-outcome check of the first distinct mixed moments of the event interventions."""
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np


def law(b,rate):
    # P(wedge) = 1/3. The other two thirds contribute a fixed exterior pair.
    pairs=[(-1,3),(0,2),(2,-1)]
    one=Counter({(2,1):72})
    for x,y in pairs:
        for u,_ in pairs:
            one[x,y]+=4-rate
            one[u,y]+=rate
    assert sum(one.values())==108
    pmf={(0,0):1}
    for _ in range(b):
        result=Counter()
        for (x,y),n in pmf.items():
            for (u,v),m in one.items():
                result[x+u,y+v]+=n*m
        pmf=result
    return {(i,j):Fraction(sum(x**i*y**j*r for (x,y),r in pmf.items()),108**b*b**(i+j))
            for i in range(4) for j in range(4)}


def check():
    # Conditional covariance of the three pairs is (−3+0−2)/3 − (1/3)(4/3).
    cov=Fraction(-19,9)
    for b in [1,2,3,5,8]:
        laws=[law(b,q) for q in range(5)]
        def mix(*indices):
            return {ij:sum(laws[q][ij] for q in indices)/len(indices) for ij in laws[0]}
        coin,event,zero,full=(mix(*a) for a in [(0,4),(2,),(0,3,3),(1,1,4)])
        sigma=cov/(3*b)
        for i,j in coin:
            if min(i,j)<2:
                assert coin[i,j]==event[i,j]==zero[i,j]==full[i,j]
            if min(i,j)<3:
                assert zero[i,j]==full[i,j]
        square=coin[2,2]-event[2,2]
        cube=zero[3,3]-full[3,3]
        assert square==Fraction(b-1,2*b)*sigma**2
        assert cube==Fraction(3*(b-1)*(b-2),8*b*b)*sigma**3
        print('Toy b, Coin−Event square covariance, Zero−Full cube covariance',b,square,cube)
    f=np.load(Path(__file__).with_name('predictions.npz'))
    sigma=f['cov'][:,1:]/2
    print('At 8192, theoretical Coin−Event square covariance, mean across all starts for A,C',
          (.5*(1-1/1024)*sigma**2).mean(0))
    print('Theoretical Zero−Full cube covariance, signed mean for oriented A,C',
          (3/8*(1-1/1024)*(1-2/1024)*sigma**3).mean(0))


if __name__=='__main__':
    check()
