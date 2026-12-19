"""Closed final-token integrals, untied label forces and the softmax metric."""
from functools import cache

import numpy as np
from scipy.special import ndtr,ndtri,softmax
from scipy.stats import qmc
from az.field import pack,unpack
from az.model import W


def density(t):
    return np.exp(-.5*t*t)/np.sqrt(2*np.pi)


def integrate(wi,r,m,s):
    """Return q times the H-L difference of the gate and token times gate."""
    h,l = ndtr(-m),ndtr(s)
    t = -r/np.where(wi==0,1,wi)
    mh = np.maximum(m,t)
    # Gate v>t on (m,infty) or (-infty,s).
    gate = l*ndtr(-mh)-h*np.maximum(0,l-ndtr(t))
    token = l*density(mh)-h*np.where(t<s,density(t)-density(s),0.)
    full = l*density(m)+h*density(s)
    token = np.where(wi>0,token,np.where(wi<0,full-token,full*(r>0)))
    return gate*np.sign(wi)/(h+l),token/(h+l)


def states(w,x):
    h = [np.zeros((len(x),len(w.Wi)))]
    for v in x.T:
        h.append(np.maximum(0,h[-1]@w.Wh.T+v[:,None]*w.Wi))
    return h


def prior(w,x,h,upstream):
    """Descent in the input and recurrent weights from a terminal hidden cotangent."""
    a,r = np.zeros_like(w.Wi),np.zeros_like(w.Wh)
    for j in reversed(range(x.shape[1])):
        g = upstream*(h[j+1]>0)
        a += x[:,j]@g
        if j:
            r += g.T@h[j]
            upstream = g@w.Wh
    return a,r


def inputs(x):
    ids = np.arange(len(x))
    b,a = x.argsort(axis=1)[:,-2:].T
    m,s = x[ids,a,None],x[ids,b,None]
    return ids,a,b,m,s


def label(w,x):
    """D and gradients through prefix, last use of tied parameters, readout."""
    n = len(x)
    ids,a,b,m,s = inputs(x)
    h = states(w,x)
    r = h[-1]@w.Wh.T
    dg,dv = integrate(w.Wi,r,m,s)
    contrast = np.eye(10)[a]-np.eye(10)[b]
    u = (w.Wo[a]-w.Wo[b])/n
    response = r*dg+w.Wi*dv
    o = (contrast.T@response)/n
    d = (u*response).sum()
    last = u*dg
    out = np.zeros((3,432))
    out[0,:272] = pack(prior(w,x,h,last@w.Wh))
    out[1,:272] = pack(((u*dv).sum(0),last.T@h[-1]))
    out[2,272:] = o.ravel()
    return d,out


@cache
def balanced(seed,power=9):
    # Uniform over all 72 ordered pairs. Same lower values and pair heights under each swap.
    v = qmc.Sobol(9,scramble=True,seed=seed).random_base2(power+6)[:36*2**power]
    m = v[:,0]**(1/9)
    s = m*v[:,1]**(1/8)
    q = np.c_[m,s,v[:,2:]*s[:,None]].reshape(36,-1,9)
    x = np.empty_like(q)
    for i,(a,b) in enumerate(zip(*np.triu_indices(9,k=1))):
        idx = [a,b]+[j for j in range(9) if j not in (a,b)]
        x[i][:,idx] = q[i]
    x = ndtri(x.reshape(-1,9))
    z = x.copy()
    ids,a,b,m,s = inputs(z)
    z[ids,a],z[ids,b]=z[ids,b],z[ids,a]
    return np.vstack((x,z))


def force(w,x):
    ds,gs = zip(*(label(w,xx) for xx in np.array_split(x,max(1,len(x)//2048))))
    return np.mean(ds),np.mean(gs,axis=0)


def ordinary(w,x):
    """Direct sampled contrast, unprojected/projected CE descent and record-only controls."""
    n = len(x)
    h = states(w,x)
    p = softmax(h[-1]@w.Wo.T,axis=1)
    y = np.eye(10)[x.argsort(1)[:,-2]]
    _,a,b,m,s = inputs(x[:,:-1])
    hi,lo = ndtr(-m),ndtr(s)
    u = np.eye(10)[a]-np.eye(10)[b]
    high = lo*(x[:,9:]>m)/(hi+lo)*u
    low = -hi*(x[:,9:]<s)/(hi+lo)*u
    def grad(z):
        return pack((*prior(w,x,h,z@w.Wo),z.T@h[-1]))/n
    return np.stack([grad(z) for z in (y-p,high,low,(y-p)*(x[:,9:]>m))])


def jacobian(w,x):
    """Softmax probabilities and the full per-example 10 × 432 logit Jacobian."""
    h = states(w,x)
    p = softmax(h[-1]@w.Wo.T,axis=1)
    j = np.zeros((len(x),10,432))
    j[:,:,272:].reshape(len(x),10,10,16)[:] = np.eye(10)[None,:,:,None]*h[-1][:,None,None,:]
    g = w.Wo
    a = j[:,:,:16]
    r = j[:,:,16:272].reshape(len(x),10,16,16)
    for i in reversed(range(10)):
        d = g*(h[i+1][:,None,:]>0)
        a += d*x[:,None,None,i]
        if i:
            r += d[:,:,:,None]*h[i][:,None,None,:]
            g = d@w.Wh
    return p,j


def geometry(w,x):
    metric = np.zeros((432,432))
    for xx in np.array_split(x,max(1,len(x)//512)):
        p,j = jacobian(w,xx)
        j -= p[:,None,:]@j
        j *= np.sqrt(p)[:,:,None]
        z = j.reshape(-1,432)
        metric += z.T@z
    return metric/len(x)
