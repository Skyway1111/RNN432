"""Predict cancellation between earlier and terminal uses of the shared matrix."""
import sys

import numpy as np
from az import response
from az.field import pack
from base import AGE, D, DEN, END, R, center, dot, panel, read, seed, write
from bound import certificate
from flow import Point, integrate, inv, matrices, rate
from predict import STOPS, design, force_data, mean_force

EARLY = 1024
METHODS = ("raw","H","uniform","diag","sign","ridge")
KINDS = ("V","T")


def gram(a,b):
    x,y,z = np.sum(a*a),np.sum(b*b),np.sum(a*b)
    return np.array([x,y,z,z/np.sqrt(x*y) if x*y else 0.])


def gauge(w,p):
    """Columns are infinitesimal positive rescalings, in inverse-P coordinates."""
    a,r,o = matrices(w)
    g = np.stack([pack((a*d,r*(d[:,None]-d),-o*d)) for d in np.eye(16)])
    return np.linalg.qr((g/np.sqrt(p)).T)[0]


def transfer(eig,age):
    """Adam response to one constant unit descent force in each scaled mode."""
    eig = np.minimum(eig,36/rate(END-1,age))
    y,m = np.zeros_like(eig),np.zeros_like(eig)
    curve = []
    for t in range(END):
        m = .9*m+.1*(1-eig*y)
        eta = rate(t,age)
        y = (1-.001*eta)*y+eta*m/(1-.9**(age+t+1))
        if t+1 in STOPS:
            curve.append(y)
    return np.stack(curve)


def fields(mean):
    v,last,_,_,l,lin = mean
    f = np.zeros((2,2,D))
    f[:,0] = last,last+lin
    f[0,1,R] = v[R]-last[R]
    f[1,1,R] = (v+l)[R]-(last+lin)[R]
    return f


def offset(i):
    return np.random.default_rng(seed(i,8)).choice([-1.,1.],size=D)


def forecast(i,state,mean,H,K,age):
    w,_,v = state
    p = inv(v,0,age)
    root = np.sqrt(p)
    L,K = [h*np.outer(root,root) for h in (H,K)]
    K *= np.trace(L)/np.trace(K)
    f = fields(mean)*root
    eig,basis = np.linalg.eigh(L)
    values,q = np.linalg.eigh(K)
    times = transfer(eig,age)
    amp = f@basis
    proj = offset(i)
    g = gauge(w,p)
    gauge_error = max(abs(L@g).max(),abs((mean*root)[[0,2,3,4]]@g).max())
    assert gauge_error<1e-7
    t_sigma = np.cumsum([rate(t,age) for t in range(END)])[np.array(STOPS)-1]
    curves = dict(
        raw=np.broadcast_to(f,(len(STOPS),*f.shape)),
        H=(amp*times[:,None,None])@basis.T,
        uniform=((f@q)*transfer(values,age)[:,None,None])@q.T,
        diag=f*transfer(np.diag(L),age)[:,None,None],
        sign=(((f*proj)@basis)*times[:,None,None])@basis.T*proj,
        ridge=(amp/(eig+1/t_sigma[:,None,None,None]))@basis.T)
    assert tuple(curves)==METHODS
    out = {"w":curves["H"]*root,"gauge_error":gauge_error}
    for name,d in curves.items():
        out[name] = np.array([[gram(*a) for a in row] for row in d])
    bands = np.searchsorted([.001,.1,1.],eig*rate(0,age),side="right")
    out["bands"] = np.array([[gram(*(force[:,bands==k])) for k in range(4)] for force in amp])
    out["scale"] = np.array([eig[-1],values[-1]])*rate(END-1,age)
    out["gauge"] = np.array([[gram(*(a@g)),gram(*a)] for a in curves["H"][-1]])
    return out


def integrated(a,T):
    b = a.h[9]@a.r.T
    h = integrate(a.a,b)[0]+.5*b
    z = h@a.o.T
    g = a.force(T,"I")+a.linear_mean(T)[0]
    return dot(T,z).mean(),g


def susceptibility(i,w):
    """Independent conditional numerator and gradient of normalized alignment."""
    x,T = force_data(panel(i,3),15)
    g = np.zeros(D)
    r = np.zeros(D)
    n = s = 0.
    for j in range(0,len(x),2048):
        rows,t = x[j:j+2048],T[j:j+2048]
        ctrl = rows.copy()
        ctrl[:,8] = 0.
        a = Point(w,rows)
        z = center(a.h[-1]@a.o.T)
        u,b = integrated(a,t)
        v,c = integrated(Point(w,ctrl),t)
        n += u-v
        g += b-c
        s += dot(z,z).mean()
        r += a.back((z@a.o)*a.masks[9],z.T@a.h[-1],a.masks)
    scale = 2048/len(x)
    Z = n*scale/(DEN*np.sqrt(s*scale))
    return Z,(g-n*r/s)*scale/(DEN*np.sqrt(s*scale))


def prior(i,early):
    p = read("prior",i)
    start = read("start",i)
    state = start["state"]
    w,_,v = state
    full = forecast(i,state,p["mean"],p["H"],p["K"],AGE)
    full["cert"] = certificate(w,design(panel(i,2),12),inv(v,0),p["K"])
    z,grad = susceptibility(i,w)
    full["prior_Z"] = z
    full["blind_Z"] = p["blind"]@grad
    full["local_Z"] = grad@(inv(v,0)*p["mean"][0])
    full["by_Z"] = full["w"]@grad
    full["grad"] = grad
    if early:
        a = start["early"]
        H,K = response.curvature(matrices(a[0]),design(panel(i,5),11))
        f = mean_force(a[0],i,True)
        for key,r in forecast(i,a,f,H,K,EARLY).items():
            full["early_"+key] = r
    write("routes",i,**full)


if __name__=="__main__":
    for i in map(int,sys.argv[2:]):
        prior(i,sys.argv[1]=="early")
