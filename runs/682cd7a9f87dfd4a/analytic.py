"""Conditional recurrent credit in closed form, and forecasts made at the cut."""
import sys
from hashlib import sha256

import numpy as np
from scipy.special import ndtr, ndtri, softmax

from spec import *


def ranks(x):
    n = len(x)
    a,b = x[:,:8].argsort(1)[:,-2:].T
    r = np.arange(n)
    return b,a,ndtr(x[r,b]),ndtr(x[r,a])


def split(w,x):
    """Integrate the six terminal adjoints over x10. Inputs are the first nine."""
    a,r,o = unpack(w)
    hs = cond(w,x,True)
    prev = hs[:,-1]@r.T
    cut = ndtr(-prev/np.where(a!=0,a,1))
    lower = np.where(a>0,cut,np.where((a==0)&(prev<=0),1.,0.))
    upper = np.where(a<0,cut,1.)
    m,s,f,u = ranks(x)
    y = ndtr(x[:,8,None])
    f,u = f[:,None],u[:,None]
    high = y>f

    def interval(l,h):
        bot,top = np.maximum(lower,l),np.minimum(upper,h)
        return bot,top,(top-bot).clip(min=0)

    # A. x10 largest among the other nine. Denominator f + 1-Phi(x10).
    def part_a(top):
        _,t,width = interval(f,top)
        return width, f*np.log1p(width/(f+1-t))
    _,ahi = part_a(y)
    width,low = part_a(1.)
    alo = (y<f)*(low-width)

    # B. x10 second. Denominator 1-f + Phi(x10).
    def part_b(bot):
        b,_,width = interval(bot,f)
        return width, (1-f)*np.log1p(width/(1-f+b))
    width,low = part_b(u)
    bhi = high*(width-low)
    blo = -part_b(np.maximum(y,u))[1]
    # D. Neither. Label pair is PMF on the top two of the first eight.
    width = interval(0.,u)[2]
    dhi = width*high*u/(1-f+u)
    dlo = -width*(y<u)*(1-f)/(1-f+u)
    va,vb,vd = o[m]-o[9],o[9]-o[m],o[s]-o[m]
    d = np.stack((ahi*va,alo*va,bhi*vb,blo*vb,dhi*vd,dlo*vd))
    # Centering is essential to define the last-coordinate part unambiguously.
    veto = (ahi+alo)*(o.mean(0)-o[9])
    return hs,d,veto


def reverse(hs,d,r,j):
    """Expected Rjj contributions by example group and occurrence, ordered t=2,...,10."""
    terms = np.empty((len(d),9))
    for t in range(8,-1,-1):
        terms[:,t] = (d[:,:,j]*hs[None,:,t,j]).mean(1)
        if t:
            d = (d@r)*(hs[None,:,t,:]>0)
    return terms


def stats(w,x,j,k):
    a,r,o = unpack(w)
    hs,d,veto = split(w,x)
    terms = reverse(hs,d,r,j)
    h = hs[:,-1]
    pair = d[:2].sum(0)
    other = (pair[:,k]*h[:,k]).mean()
    direct = np.mean(h[:,j]*veto[:,j])
    row = np.mean(h*pair[:,j,None],0)
    col = np.mean(pair*h[:,j,None],0)
    return terms,np.array([direct,other]),row,col


def challenge(x):
    """Conditional Gaussian on H by exchanging the locations of ranks 1 & 2 with 9 & 10."""
    a = x.copy()
    row = np.arange(len(x))
    for last,start in [(8,0),(9,1)]:
        j = np.argmax(np.where(np.arange(10)==(8 if start else -1),-np.inf,a),axis=1)
        a[row,j],a[:,last] = a[:,last].copy(),a[row,j].copy()
    assert np.all(a[:,8]>a[:,9]) and np.all(a[:,9]>a[:,:8].max(1))
    return a


def actual(w,x,j):
    a,r,o = unpack(w)
    hs = cond(w,x,True)
    p = softmax(hs[:,-1]@o.T,axis=1)
    d = (p@o[:,j]-o[9,j])*hs[:,-2,j]*(hs[:,-1,j]>0)
    return d.mean()/90


def curvature(w,x,j):
    a,r,o = unpack(w)
    hs = cond(w,x,True)
    dh = np.zeros_like(hs[:,0])
    for t in range(1,10):
        dh = dh@r.T
        dh[:,j]+=hs[:,t-1,j]
        dh*=hs[:,t]>0
    p = softmax(hs[:,-1]@o.T,axis=1)
    dz = dh@o.T
    return np.mean(np.sum(dz*dz*p,1)-np.sum(dz*p,1)**2)


def multiplier(v,h=0.,age=CUT,steps=64):
    z,m = 0.,0.
    for t in range(age,age+steps):
        m = .9*m+.1*(1-h*z)
        z = (1-.001*LR[t])*z+LR[t]*m/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
    return z


FIELDS = 'beta veto gain accuracy m v j_gate arm_alt dA dA64 dA64_curve dAall dAall64 dB dC dA_earlier other64 dA_veto64 ce64 hess'.split()


def forecast(state,panels):
    site_panel,prefix,natural,H = panels
    w,m,v = state.astype(float)
    j,k = select(w,site_panel)
    a,r,o = unpack(w)
    terms,(veto,other),row,col = stats(w,prefix,j,k)
    idx = 16+17*j
    beta = -r[j,j]
    dA,dB,dD = terms[:,-1].reshape(3,2).sum(1)
    g = multiplier(v[idx])
    h = curvature(w,natural,j)
    g2 = multiplier(v[idx],h)
    all_a = terms[:2].sum()
    hs = cond(w,natural,True)
    acc = ((hs[:,-1]@o.T).argmax(1)==natural.argsort(1)[:,-2]).mean()
    inc = np.diff(np.maximum.accumulate(np.pad(natural,((0,0),(1,0))),axis=1),axis=1)
    mse = np.mean((hs[:,:,j]/a[j]-inc)**2)
    se = np.mean((hs[:,:,k]/(a[k] if a[k]>0 else 1.)-inc)**2)
    values = [beta,o[:,j].mean()-o[9,j],g,acc,m[idx],v[idx],mse,se,dA,dA*g,dA*g2,
              all_a,all_a*g,dB,dA+dB+dD,all_a-dA,other*multiplier(v[16+17*k]),veto*g,
              actual(w,H,j)*g,h]
    assert len(values)==len(FIELDS) and np.isfinite(values).all()
    return [j,k],terms,row,col,values


def panels(seed):
    site = np.random.default_rng(seed).normal(size=(2048,10))
    pre = np.random.default_rng(seed+1).normal(size=(8192,9))
    iid = np.random.default_rng(seed+2).normal(size=(2048,10))
    force = challenge(np.random.default_rng(seed+3).normal(size=(2048,10)))
    return site,pre,iid,force


def freeze(states,seed=TEST):
    x = panels(seed)
    arrays = [np.array(a) for a in zip(*(forecast(s,x) for s in states))]
    return dict(zip(('sites','terms','row','col','forecast'),arrays))


def quadrature(w,x):
    """Independent reference integrates the projected target by sorting all ten on each piece."""
    a,r,o = unpack(w)
    hs,d,veto = split(w,x)
    nodes,weights = np.polynomial.legendre.leggauss(16)
    ans = np.zeros_like(d)
    for i,(row,h) in enumerate(zip(x,hs[:,-1])):
        f = np.r_[0.,1.,ndtr(row),ndtr(-(r@h)/a)]
        f.sort()
        width = np.diff(f)
        z = (f[:-1,None]+.5*width[:,None]*(1+nodes)).ravel()
        mass = (.5*width[:,None]*weights).ravel()
        live = (z>0)&(z<1)&(mass>0)
        xx = np.broadcast_to(np.r_[row,0.],(live.sum(),10)).copy()
        xx[:,9] = ndtri(z[live])
        order = xx.argsort(1)
        target = np.eye(10)[order[:,-2]]
        keep = np.delete(np.arange(10),8)
        s,m = keep[xx[:,keep].argsort(1)[:,-2:]].T
        rows = np.arange(len(xx))
        pm,ps = ndtr(-xx[rows,m]),ndtr(xx[rows,s])
        q = np.zeros_like(target)
        q[rows,m],q[rows,s] = pm/(pm+ps),ps/(pm+ps)
        mid = order[:,-2]==8
        q[mid] = target[mid]
        g = ((q-target)@o)*((h@r.T+xx[:,9,None]*a)>0)
        cat = np.where(m==9,0,np.where(s==9,2,4))+(order[:,-1]!=8)
        np.add.at(ans[:,i],cat,g*mass[live,None])
    return abs(d-ans).max()


def development():
    path = CACHE/'archive.npz'
    assert sha256(path.read_bytes()).hexdigest()=='1bbd99bd38a4f52b49f9b2931acb7f65ab57329ba7e01f232e32f1a331d37510'
    weights = np.load(path)['pre']
    a,b,x,H = panels(DEV+300)
    print('Archived 6b57daa development only. Selected at 8192, positions A high/low, B high/low, D high/low.')
    errors = [quadrature(w,b[:128]) for w in weights[:3,:,[1,15]].reshape(-1,432)]
    print('quadrature 6 modes x 18 states x 128 prefixes x 16 nodes/piece max abs',max(errors))
    assert max(errors)<1e-10
    sites = np.array([select(w,a) for w in weights[:,0,1]])
    for t in [1,3,7,15]:
        for arm,name in enumerate('NTC'):
            vals = []
            for w,(j,k) in zip(weights[:,arm,t],sites):
                aa,r,o = unpack(w)
                terms,v,_,_ = stats(w,b[:1024],j,k)
                vals.append([-r[j,j],select(w,a[:512])[0]==j,*terms[:,-1],terms[:2,:8].sum(),v[0],actual(w,H,j)])
            print(4096*(t+1),name,'beta, same j, six direct, A earlier, A veto, H actual',
                  np.round(np.mean(vals,0),6))
    data = np.stack((weights[:4,0,1],weights[:4,0,1]*0,weights[:4,0,1]*0+.1),1)
    result = freeze(data,DEV+300)
    print('forecast smoke',digest(*result.values()))


if __name__=='__main__':
    development()
