"""Independent local gradient and optimizer calculations."""
import numpy as np
from scipy.special import expit


def numpy_gradient(w, xy):
    x,y = xy
    a = w[:2]
    R = w[2:6].reshape(2,2)
    d = w[8:]-w[6:8]
    h = np.maximum(0,x[:,None]*a)
    u = np.maximum(0,h@R.T+y[:,None]*a)
    t = np.where(y<x,-1.,1.)
    dl = t*expit(t*(u@d))
    delta = dl[:,None]*(u>0)*d
    ga = delta*y[:,None]+x[:,None]*(h>0)*(delta@R)
    gr = (delta[:,:,None]*h[:,None,:]).reshape(len(x),4)
    go = u*dl[:,None]
    return np.column_stack([ga,gr,-go,go])


def torch_gradient(w, xy):
    import torch
    from torch.nn.functional import cross_entropy
    param = torch.tensor(w,requires_grad=True)
    x, y = torch.from_numpy(xy)
    a = param[:2]
    r = param[2:6].reshape(2,2)
    o = param[6:].reshape(2,2)
    h = torch.relu(x[:,None]*a)
    f = torch.relu(h@r.T+y[:,None]*a)
    cross_entropy(f@o.T,(y<x).long()).backward()
    return param.grad.numpy()


def optimizer(t,state,g,h):
    from common import rates
    w,m,v = state
    m = .9*m+.1*g
    v = .999*v+.001*h*h
    u = (m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
    return np.stack([(1-.001*rates(t))*w-rates(t)*u,m,v])


def audit_redraw(z, alt=0):
    from redraw import trial,MODES,parameters,WIDTH
    p, k = z['p'], z['k']
    row = 2+3*k
    err = []
    def check(t,before,after,x,cuts,bits,pair,cfg):
        lo,hi = cuts
        wedge = np.flatnonzero(abs(x[0]-x[1])<np.tan(WIDTH)*p*(x[0]+x[1]))
        np.testing.assert_array_equal(x[:,wedge],pair[:2,lo:hi])
        for old,new,(mask,mode) in zip(before,after,cfg):
            h = torch_gradient(old[0],x)
            native = h[row]
            batch = x.copy()
            keep = (bits[lo:hi]&mask)!=0
            batch[:,wedge[keep]] = pair[2:,lo:hi][:,keep]
            redraw = torch_gradient(old[0],batch)[row]
            g = h.copy()
            g[row] = redraw if mode&1 else native
            h[row] = redraw if mode&2 else native
            err.append(abs(optimizer(t,old,g,h)-new).max(1))
    baseline = trial(z,MODES,alt,probe=check)
    e = np.stack(err).max(0)
    assert max(e)<1.e-11
    print('torch redraw first and before last block',z['seed'],len(err),e)
    return baseline


def redraw_dev():
    import time
    import redraw as rd
    from common import old, take
    z = old(3)
    rd.library()
    tick = time.process_time()
    res = audit_redraw(take(z,0))
    print('Dev redraw CPU',time.process_time()-tick)
    print('dose',res['dose'])
    tick = time.process_time()
    rep = rd.trial(take(z,0))
    for k in res:
        np.testing.assert_array_equal(res[k],rep[k])
    print('redraw replay CPU',time.process_time()-tick)
    tick = time.process_time()
    subset = rd.trial(take(z,0),rd.POLICIES[:4])
    for key,axis in [('snaps',1),('history',1),('warm',0),('early',1)]:
        np.testing.assert_array_equal(subset[key],np.take(rep[key],range(4),axis=axis))
    print('four-arm CPU',time.process_time()-tick)


if __name__=='__main__':
    redraw_dev()
