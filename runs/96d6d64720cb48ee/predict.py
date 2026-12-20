"""Build analytic truncated-normal nodes and run the backward moment forecast."""
from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
import time
import numpy as np
from scipy.special import ndtr, ndtri, roots_jacobi
from law import TMP, contexts, model, rng, physical, iid

# rank, ranker, early sign, Hermite degree, single Gaussian, readout, Q quadrature nodes
METHODS = {
    'six':(6,0,1,10,2,0,3), 'two':(2,0,1,10,2,0,3), 'four':(4,0,1,10,2,0,3),
    'full':(0,0,1,10,2,0,3), 'trace':(6,2,1,10,2,0,3), 'pivot':(6,1,1,10,2,0,3),
    'no_sign':(6,0,0,10,2,0,3), 'linear':(6,0,1,1,2,0,3), 'frozen':(6,0,1,0,0,0,3),
    'top':(6,0,1,10,2,1,3), 'fixed':(6,0,1,10,2,3,3), 'instant':(6,0,1,10,0,0,3),
    'no_q':(6,0,1,10,2,0,0), 'plain':(0,0,1,10,0,0,0), 'cheap':(0,0,0,10,1,0,0),
    'one':(0,0,1,10,2,0,1), 'anchor':(-1,0,0,0,0,0,0), 'exposed_mean':(-1,0,0,0,0,0,3),
    'two_trace':(2,2,1,10,2,0,3), 'no_q2':(2,0,1,10,2,0,0),
    'local_mask':(0,0,1,0,2,0,3),
}


@lru_cache
def kernel():
    lib = CDLL(str(TMP / 'kernel.so'))
    lib.run.argtypes = [c_int,c_void_p,c_void_p,c_void_p,c_int,c_void_p,c_void_p,c_void_p]
    lib.trace_one.argtypes = [c_void_p,c_void_p,c_void_p,c_int,c_int,c_void_p,c_void_p,c_void_p]
    lib.run.restype = lib.trace_one.restype = None
    return lib


def ptr(a):
    assert a.dtype in (np.float64,np.int32) and a.flags.c_contiguous
    return a.ctypes.data


def orderlaw(m):
    if m == 0:
        return np.ones(1), np.ones(1)
    # F(Q)/F(T) has density 6u^5.
    v,p = roots_jacobi(m,0,5)
    return (1+v)/2, p/p.sum()


def tables(ctx,m,sub=None):
    u,p = orderlaw(m)
    cap = ndtr(ctx[:,2,None])*u
    h = ndtri(cap)
    f = [0,.20,.60,.90,1.] if sub is None else sub
    z = cap[:,:,None]*np.array(f)
    z = np.sort(np.concatenate((z,np.minimum(cap,.5)[:,:,None]),axis=-1),axis=-1)
    k = ndtri(np.maximum(z,1e-300))
    g = np.exp(-k*k*.5)/np.sqrt(2*np.pi)
    mass = np.diff(z,axis=-1)
    a = -np.diff(g,axis=-1)/np.maximum(mass,1e-40)
    s = 1-np.diff(k*g,axis=-1)/np.maximum(mass,1e-40)-a*a
    t = np.zeros((*cap.shape,26))
    t[:,:,0] = p
    t[:,:,1] = h
    t[:,:,2:2+3*mass.shape[-1]] = np.stack([mass/cap[:,:,None],a,np.maximum(0,s)],-1).reshape(*cap.shape,-1)
    return t


def bands(ctx):
    v = ndtr(ctx[:,:2])
    return np.stack((v[:,1],v[:,0]-v[:,1],1-v[:,0]),-1)


def forecast(w,ctx,opt,tab=None):
    opt = METHODS[opt] if isinstance(opt,str) else opt
    m = opt[-1]
    a = np.array(opt[:-1],dtype=np.int32)
    if tab is None:tab=tables(ctx,m)
    assert tab.shape==(len(ctx),max(1,m),26) and ctx.shape[1]==6 and w.shape==(432,)
    p = np.empty((len(ctx),6,3))
    c = np.empty((len(ctx),10))
    kernel().run(len(ctx),ptr(w),ptr(ctx),ptr(tab),m,ptr(a),ptr(p),ptr(c))
    # Phi(T), m inverse-CDF transforms and 9 truncated boundaries per cap.
    c[:,0]+=10+max(1,m)*(181+9*(180+14)+8*14+45)
    if not (p.min()>=-1e-9 and p.max()<1+1e-9):raise ValueError((p.min(),p.max(),opt))
    return p,c


def pilot(n=96,diagnostic=False):
    for b in ([0,1,2,3,4,5] if diagnostic else [0]):
        print('base',b,flush=True)
        w = model(b,1,5660000)[1]
        ctx = contexts([5660030+b,0],n)
        mass = bands(ctx)
        pred = {}
        for method in METHODS:
            t = time.process_time()
            a,c = forecast(w,ctx,method)
            pred[method] = np.einsum('nqi,ni->nq',a,mass)
            print(method,'ms/context, MAC M, E, slot SD, components, soft gates',
                  *[f'{v:.7g}' for v in ((time.process_time()-t)*1000/n,c[:,:6].sum()/n/1e6,
                      pred[method].mean(),pred[method].std(axis=1).mean(),*c[:,8:].mean(0))],flush=True)
        if diagnostic:
            y = []
            for h in range(2):
                u = rng([5660040+b,h]).random((n,1024,7))
                rows = iid(ctx,u)
                hit = physical(w,rows)==rows.argsort(axis=-1)[:,:,-2]
                q = u[:,:,:6].argmax(axis=-1)
                y.append(np.column_stack([(hit*(q==i)).sum(1)/(q==i).sum(1) for i in range(6)]))
            y=np.array(y)
            print('method MSE bias within MSE explained')
            for name,p in pred.items():
                e=p-y
                m=e.mean(2)
                de=e-m[:,:,None]
                yy=y-y.mean(axis=2,keepdims=True)
                print(name,' '.join(f'{v:.6g}' for v in ((m[0]*m[1]).mean(),e.mean(),(de[0]*de[1]).mean(),
                     1-(de[0]*de[1]).mean()/(yy[0]*yy[1]).mean())))
if __name__=='__main__':
    import sys
    pilot(int(sys.argv[1]),len(sys.argv)>2)
