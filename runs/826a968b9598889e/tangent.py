"""Directional population Hessian including moving ReLU boundaries."""
import numpy as np
from scipy.special import softmax

from az import field
from base import CUT, T, POST, TIMES, panel, read
from flow import Point, batches, design, inverse, labels
from predict import linear
from score import Scores, counts

DOSES = (1., .125)
OBJECTIVES = ("Z", "N", "copy", "Zheld", "Nheld")
CURVES = ("localZ", "localN", "smoothZ", "smoothN", "surfaceZ", "surfaceN", "smallZ", "smallN")


def tangent(a, y):
    da, dr, _ = field.unpack(y,16,10)
    dh = np.zeros_like(a.h)
    for t in range(10):
        du = dh[t] @ a.model.Wh.T+a.h[t] @ dr.T+a.x[:,t:t+1]*da
        dh[t+1] = du*a.open[t]
    return dh


def residual(a,y,dh,adj):
    """Smooth derivative of Jᵀadj for a frozen adjoint, within the active masks."""
    _, r, o = a.model
    _, dr, do = field.unpack(y,16,10)
    d = adj @ o
    z = adj @ do
    da = np.zeros(16)
    rr = np.zeros((16,16))
    for t in range(9,-1,-1):
        z *= a.open[t]
        d *= a.open[t]
        da += a.x[:,t] @ z
        rr += z.T @ a.h[t]+d.T @ dh[t]
        if t:
            d,z = d @ r,z @ r+d @ dr
    return np.concatenate([da,rr.ravel(),(adj.T @ dh[-1]).ravel()])/len(adj)


def coefficients(a, only=None):
    """Return density times signed loss derivative at each isolated boundary."""
    x = a.x
    wi, r, o = a.model
    assert np.all(wi!=0.)
    rows = np.repeat(np.arange(len(x)),16)
    unit = np.tile(np.arange(16),len(x))
    idx = np.arange(len(rows))
    out = {}
    for t in range(1,10):
        if only is not None and only!=t:
            continue
        bias = a.h[t] @ r.T
        root = -bias/wi
        density = np.exp(-.5*root**2)/np.sqrt(2*np.pi)/np.abs(wi)
        xr = x[rows].copy()
        xr[:,t] = root.ravel()
        pre = bias[rows]+xr[:,t:t+1]*wi
        pre[idx,unit] = 0.
        hr = np.maximum(pre,0.)
        masks = []
        for j in range(t+1,10):
            hr = np.maximum(hr @ r.T+xr[:,j:j+1]*wi,0.)
            masks.append(hr>0)
        adj = (softmax(hr @ o.T, axis=1)-labels(xr)) @ o
        for mask in reversed(masks):
            adj = (adj*mask) @ r
        out[t] = root, adj[:,idx,unit].reshape(2,len(x),16)*density
    return out


def boundary(a,y,dh,coeff):
    """Apply the symmetric operator sum E[density ℓ b bᵀ] to one vector."""
    x, r = a.x, a.model.Wh
    da,dr,_ = field.unpack(y,16,10)
    prop = np.zeros((2,len(x),16))
    ga = np.zeros((2,16))
    gr = np.zeros((2,16,16))
    for t in range(9,-1,-1):
        prop *= a.open[t]
        ga += (prop*x[None,:,t:t+1]).sum(1)
        if t in coeff:
            root, signed = coeff[t]
            ydot = dh[t] @ r.T+a.h[t] @ dr.T+root*da
            force = signed*ydot
            ga += (force*root).sum(1)
            prop += force
        if t:
            gr += prop.transpose(0,2,1) @ a.h[t]
            prop = prop @ r
    return np.concatenate([ga,gr.reshape(2,-1),np.zeros((2,160))],1)/len(x)


def projected(a, z, coeff, y, p, pred):
    """Fast modes plus the exact initial weight contrast, in scaled coordinates."""
    s = np.sqrt(p)
    q = np.linalg.qr(np.column_stack([pred["fast"],y/s]))[0]
    v = q*s[:,None]
    gate, smooth = [], []
    for d in v.T:
        dh = tangent(a,d)
        gate.append(boundary(a,d,dh,coeff) @ v)
        smooth.append(np.stack([residual(a,d,dh,t) for t in a.p-z]) @ v)
    j, r = (np.stack(g,1) for g in (gate,smooth))
    for x in j,r:
        np.testing.assert_allclose(x,x.transpose(0,2,1),atol=1e-8)
    change = np.concatenate([j+r,j,r])
    m = np.zeros((len(change),len(y)))
    scaled = v/p[:,None]
    d = m+y
    hist = [d]
    for t,eta in enumerate(POST[:T]):
        u = ((d @ scaled)[:,None,:] @ change)[:,0] @ scaled.T
        m = .9*m+.1*(d @ pred["h"]+u)
        d = (1-.001*eta)*d-eta*p*m/(1-.9**(CUT+t+1))
        hist.append(d)
    d = np.stack(hist,axis=1)
    eig = np.linalg.eigvalsh(v.T @ pred["h"] @ v+change)
    return dict(proj=d @ pred["hyp"],motion=d[:2],gates=j,interior=r,eig=eig)


def forecast(i, cut, pred):
    w = cut["A"][0]
    y = cut["B"][0]-w
    p = inverse(cut["A"][2],CUT)
    h = pred["h"]
    hy = h @ y
    x, z = design(panel(i,6),13)
    a = Point(w,x)
    dh = tangent(a,y)
    smooth = np.array([residual(a,y,dh,adj) for adj in a.p-z])
    root = Point(w,x[:2048])
    coeff = coefficients(root)
    jump = boundary(root,y,dh[:,:2048],coeff)
    modes = projected(root,z[:,:2048],coeff,y,p,pred)
    b = Point(w+.125*y,x)
    small = np.array([(b.back(b.p-t)-a.back(a.p-t))*8 for t in z])
    secants = np.vstack([hy+smooth+jump, hy+smooth, hy+jump, small])
    d, ok = linear(h,p,y,np.array([]),secants)
    return dict(smooth=smooth,jump=jump,small=small,tangent=d @ pred["hyp"],valid=ok,
                scalar=secants @ (p*hy)/(hy @ (p*hy)), **modes)


def anchor(i):
    """Keep A and both P fixed. Run differential training on actual suffix batches."""
    cut,pred = read("cut",i),read("pred",i)
    projected_motion = read("tangent",i)["motion"]
    base = cut["A"][0]
    y = cut["B"][0]-base
    p = inverse(cut["A"][2],CUT)
    shape = (len(DOSES),len(OBJECTIVES))
    d = np.zeros((*shape,432))+np.array(DOSES)[:,None,None]*y
    m = np.zeros_like(d)
    hist = [d]
    for t,(x,z) in enumerate(batches(i,2,T)):
        a = Point(base,x)
        g = [a.back(a.p-label) for label in z]
        dg = np.empty_like(d)
        for j in range(len(DOSES)):
            for l in range(len(OBJECTIVES)):
                b = Point(base+d[j,l],x)
                if l==2:
                    dg[j,l] = b.back(b.p-a.p)
                else:
                    v = l%3
                    dg[j,l] = b.back(b.p-z[v], a.open if l>2 else None)-g[v]
        m = .9*m+.1*dg
        d = (1-.001*POST[t])*d-POST[t]*p*m/(1-.9**(CUT+t+1))
        hist.append(d)
    hist = base+np.stack(hist,axis=2)
    states = np.concatenate([np.full((len(DOSES),1,T+1,432),base),hist],axis=1)
    L = []
    pairs = np.empty((len(DOSES),len(OBJECTIVES),len(TIMES),4),int)
    modal = np.empty((len(DOSES),2,len(TIMES),4),int)
    for k,dose in enumerate(DOSES):
        data = {"A":cut["A"],"B":cut["B"].copy()}
        data["B"][0] = base+dose*y
        ev = Scores(data, 2039000 if i<0 else 2030000)
        L.append(ev.L(states[k:k+1])[0])
        for j,t in enumerate(TIMES):
            h = ev.choice(base+dose*pred["d"][0,t])
            for l in range(len(OBJECTIVES)):
                b = ev.choice(hist[k,l,t])
                pairs[k,l,j] = counts(ev.a0,b,ev.a0,h)
                if l<2:
                    modal[k,l,j] = counts(ev.a0,b,ev.a0,ev.choice(base+dose*projected_motion[l,t]))
    return dict(anchor=np.array(L),anchorPairs=pairs,modalPairs=modal)
