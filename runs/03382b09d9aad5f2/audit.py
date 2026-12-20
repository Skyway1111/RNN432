"""Independent strict feasibility by exact elimination in small regions. No LP in the reference."""
from io import BytesIO
from itertools import product
from math import gcd

import numpy as np

from data import ROOT, Network, draw, models, rng, tiny
from exact import Case, static_coeffs
from solve import Query, Hull


def possible(rows):
    """All affine forms (constant last) must be strictly positive."""
    while rows:
        reduced = set()
        for line in rows:
            if any(line[:-1]):
                d = gcd(*line)
                reduced.add(tuple(j//d for j in line))
            elif line[-1] <= 0:
                return False
        if not reduced:
            return True
        def cost(j):
            return sum(r[j]>0 for r in reduced)*sum(r[j]<0 for r in reduced)
        k = min(range(len(next(iter(reduced)))-1),key=cost)
        upper, lower, rows = [], [], []
        for r in reduced:
            coeff = r[k]
            other = r[:k]+r[k+1:]
            if coeff < 0:
                upper.append((-coeff,other))
            elif coeff > 0:
                lower.append((coeff,other))
            else:
                rows.append(other)
        for a,u in upper:
            for b,l in lower:
                rows.append(tuple(a*v+b*w for v,w in zip(l,u)))
    return True


def cells(case,r,only_pair=False):
    """Strict feasibility extends to an open piece in all nonfixed coordinates."""
    movable = [i for i,x in enumerate(r) if x > 0]
    segments = []
    for i in movable:
        cuts = sorted({-r[i],r[i],*[-v for v in case.z[i] if abs(v) < r[i]]})
        segments.append(list(zip(cuts,cuts[1:])))
    n = len(movable)
    count = 0
    for box in product(*segments):
        count += 1
        rows = []
        left = [0]*case.d
        for j,(i,(l,h)) in enumerate(zip(movable,box)):
            unit = [int(k==j) for k in range(n)]
            left[i] = l
            rows.extend([unit+[-l],[-q for q in unit]+[h]])
        for cell,t in enumerate(case.labels):
            for y,o in enumerate(case.o):
                if t == y or (only_pair and y not in case.labels):
                    continue
                f = [(a-b)*int(z[cell]+left[i]>=0) for i,(a,b,z) in enumerate(zip(case.o[t],o,case.z))]
                const = sum(u*z[cell] for u,z in zip(f,case.z))
                rows.append([f[i] for i in movable]+[const])
        if possible(rows):
            return True,count
    return False,count


def check(w, data, i, spec):
    d = 4
    p,x,y,_ = data
    case = Case(static_coeffs(w,d),p[i,0],x[i],y[i])
    net = Network(w,d)
    z,delta = net.prepare(data)
    r = case.radius(spec)
    query = Query(case,net,z[i],delta[i]*spec/8,r,2047)
    # Don't provide a shared or D solution to the LP. Test it independently.
    raw = query.query(None,None)
    sign,val,leaves = case.check(r,BytesIO(raw))
    brute,n = cells(case,r)
    assert sign == 0 or sign == (1 if brute else -1), (i,spec,brute,sign,val)
    if case.shared(r) is not None:
        assert brute
    return [brute,sign<0,val==0 and sign<0,n,leaves,query.nodes,sign==0]


def examples():
    a = [1,-1,0,0]
    r = [[0,0,1,-1],[0,0,-1,1],[1,0,0,0],[0,1,0,0]]
    o = [[1,1,0,0],[0,0,2,2],[0,0,0,0]]
    w = np.r_[a,np.ravel(r),np.ravel(o)].astype(float)
    inputs = np.array([[[1.,-1.],[-1.,1.]]]),np.array([[2.,-2.]]),np.array([[0,1,1,0]]),None
    result = []
    for l in (2.,0.,4.):
        w[-6:-4] = l
        result.append(check(w.copy(),inputs,0,8))
    w[-6:-4] = 2.
    w[-12:-4] = w[-12:-4].reshape(2,4)[::-1].ravel()
    result.append(check(w.copy(),inputs,0,8))
    assert result[0][0] and not result[1][0] and not result[3][0]
    print('analytic |s+t| gate fixtures [feasible, impossible, zero, cells, leaves, LP nodes, unknown]',result)
    warm = Hull(np.array([[1.,-1.],[-.5,1.]]),np.array([0,0]),1)
    value,x,y = warm.get()
    np.testing.assert_allclose(np.r_[value,x,y],np.array([1,4,3,3,4])/7,atol=1.e-12)
    print('analytic 2-column hull margin 1/7 and primal-dual agreement',value)


def brute():
    seeds,ws = tiny()
    out = []
    for i in range(20):
        data = draw(ROOT+8800+i,4,3)
        for h in (0,1,2):
            for j in range(4):
                out.append(check(ws[i,h],data,j,8))
    print('4x3 actual starts',seeds[0],seeds[19],'all cuts, 4 rows, independent enumeration',np.sum(out,0))
    g = rng(ROOT+8830)
    fixed = []
    for i in range(64):
        w = g.integers(-2,3,32).astype(float)
        data = (np.array([[[1.,-1.],[-1.,1.]]]),np.array([[2.,-2.]]),np.array([[0,1,1,0]]),None)
        for q in (1,8,32):
            fixed.append(check(w,data,0,q))
    print('dyadic signed and degenerate synthetic 4x3',np.sum(fixed,0))


def check_logits():
    from experiments.quartet import decompose
    _,weights = models(True)
    data = draw(ROOT+8850,32)
    p,x,y,_ = data
    g = rng(ROOT+8851)
    for model in weights[:4]:
        for w in model:
            net = Network(w)
            v,delta = net.prepare(data)
            z,_,_,_,m,*_ = decompose(w,(p,x,y[:,0],y[:,1],np.full(len(p),1/len(p))),False)
            np.testing.assert_array_equal(net.margins(v,y)[0]>0,m[:,2])
            scale = 2.**g.integers(-3,4,16)
            order = g.permutation(16)
            rescaled = np.r_[(net.a*scale)[order],
                             (net.R*scale[:,None]/scale)[order][:,order].ravel(),(net.O/scale)[:,order].ravel()]
            alt = Network(rescaled)
            u,ds = alt.prepare(data)
            np.testing.assert_allclose(ds,(delta*scale)[...,order],atol=1.e-10)
            fraction = g.uniform(-1,1,size=delta.shape)
            np.testing.assert_allclose(net.live(v,(delta*fraction)[:,None]),
                                       alt.live(u,(ds*fraction[:,order])[:,None]),atol=1.e-10)
            for i in range(len(p)):
                case = Case(static_coeffs(w),p[i,0],x[i],y[i])
                np.testing.assert_allclose([case.d4/(4*case.den),case.t4/(4*case.den)],
                                           [z[i,0],z[i,1:].max()],atol=1.e-10)
                logits = net.live(v[i],delta[i]*fraction[i])
                direct = case.direct(case.radius(8),fraction[i])
                margin = net.margins(v[i:i+1],y[i:i+1],delta[i]*fraction[i])[0][0]
                assert abs(direct-margin) < 1.e-10
                assert np.isfinite(logits).all()
    print('independent experiments.quartet D,T,Y, positive gauge/permutation, random shift 384/384 agree')


if __name__ == '__main__':
    examples()
    brute()
    check_logits()
