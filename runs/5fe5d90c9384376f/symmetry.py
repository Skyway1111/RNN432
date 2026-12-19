"""Independent exact checks, including inactive cells and coincident thresholds."""
from itertools import product
from geometry import regions,mass,check
from sim import np, support, load, sites
from transplant import selector, edits, aligned


def equivalent(w):
    a=np.array([.5,4.])
    out=np.empty_like(w)
    out[:2]=(w[:2]*a)[::-1]
    out[2:6]=(w[2:6].reshape(2,2)*a[:,None]/a[None,:])[::-1,::-1].ravel()
    out[6:]=(w[6:].reshape(2,2)/a)[:,::-1].ravel()
    return out


def audit():
    grid=np.array([(*entries[:6],0.,0.,*entries[6:]) for entries in product([-1,0,1],repeat=8)],float)
    check(grid)
    pred=load('predU')['snaps'][:128,-1,:4]
    err=0.
    count=0
    for row in pred:
        for w in row:
            s=equivalent(w)
            assert support(w)==support(s)
            err=max(err,float(abs(mass(regions(w))-mass(regions(s))).max()))
        for i,j in [(0,1),(1,0),(2,3),(3,2)]:
            s,d=row[i],row[j]
            if not (aligned(s) and aligned(d)) or (support(s)==3)==(support(d)==3): continue
            out=edits(s,d,selector(s,d))
            assert support(out['cell'])==support(d) and support(out['R'])==support(s)
            count+=1
    print('decision mass max discrepancy after hidden permutation and dyadic rescaling',err,
          'paired forecast edit checks',count)
    assert err<1.e-13


if __name__=='__main__': audit()
