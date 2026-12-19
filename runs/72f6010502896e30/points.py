import ctypes as ct
from functools import cache
import numpy as np
from scipy.special import ndtri,ndtr
from closure import I,P,CACHE,CAPS,geometry

@cache
def points():
    f=ct.CDLL(str(CACHE/'points.so')).stagger
    f.argtypes=[P,P,P,I,P]
    f.restype=ct.c_double
    return f

def allocate(g,cap):
    # Nominal dense iid arithmetic, collapse first step and share W h before x_k.
    k=g[:,12].astype(np.int64)
    prefix=272+int(np.sum(650+32+(k-2)*272+256+64))
    increment=3*(16+(9-k)*272+160+10+30)
    m=(cap-prefix)//increment.sum()
    amount=prefix+m*increment.sum()
    sub=increment.cumsum()+amount<=cap
    repeats=m+sub.astype(int)
    charged=int(amount+increment[sub].sum())
    assert repeats.min()>=1 and charged<=cap
    return repeats,charged

def make(g,cap,k):
    n=len(g)
    repeats,paid=allocate(g,cap)
    i=np.arange(n)
    idx=g[:,10:13].astype(int)
    # Allocate a separate uniform stratum to every node in each label interval.
    gen=np.random.Generator(np.random.PCG64([2407000,k]))
    mass=g[:,18:21].astype(float)
    endpoints=np.column_stack([g[i,idx[:,2]],g[i,idx[:,1]],g[i,idx[:,0]],g[:,13]])
    prob=ndtr(-endpoints.astype(float))
    labels=idx[:,[1,2,0]]
    weight=g[:,15:18].astype(float)*mass
    weight/=weight.sum()
    packets=[];groups=[];ordered=[]
    for t in range(2,10):
        for m in np.unique(repeats):
            j=i[(idx[:,2]==t)&(repeats==m)]
            if not len(j):continue
            rl=prob[j,:3];rh=prob[j,1:]
            u=np.stack([(gen.permutation(len(j))+.5)/len(j) for _ in range(3*m)],1)
            u=(np.arange(m)+u.reshape(-1,3,m))/m
            v=-ndtri(rl[:,:,None]+u*(rh-rl)[:,:,None])
            a=np.column_stack([g[j,:10],labels[j],weight[j]/m,v.reshape(len(j),3*m)])
            a=np.pad(a,((0,-len(a)%16),(0,0)))
            groups.append((int(t),int(m),len(a)//16))
            packets.append(a.reshape(-1,16,a.shape[1]).transpose(0,2,1).ravel())
            ordered.append(np.pad(j,(0,-len(j)%16),constant_values=n))
    return (np.concatenate(packets).astype('f'),np.array(groups,np.int32),paid,
            np.concatenate(ordered),mass/repeats[:,None],int(3*repeats.sum()))

@cache
def grid(k,mult=1):
    return make(geometry(k),int(CAPS[k])*mult,k)

def apply(w,bank,record=False):
    p,data,paid,order,coef,_=bank
    assert w.shape==(432,) and w.flags.c_contiguous and w.dtype==np.float32
    raw=np.empty((len(order)//16,3,16),'f') if record else None
    value=points()(w.ctypes.data,p.ctypes.data,data.ctypes.data,len(data),raw.ctypes.data if record else None)
    if not record:return value
    out=np.empty((len(coef)+1,3),'f')
    out[order]=raw.transpose(0,2,1).reshape(-1,3)
    return value,paid,out[:-1]*coef

@cache
def lattice_fn():
    f=ct.CDLL(str(CACHE/'points.so')).lattice
    f.argtypes=[P,P,I]
    f.restype=ct.c_double
    return f

@cache
def lattice(k,mult=1):
    from controls import regular
    base,k0=272,k
    if mult in (2,4):k+=int(mult==4)+1
    if k<9:
        z,n,paid,_=regular('dense',k)
    else:
        from controls import lattice_module,pack
        cap=mult*int(CAPS[k0])
        l=lattice_module()
        X,Q=l.inputs(*l.strata(cap-base,2488))
        n=len(Q)
        z=pack(X.numpy(),Q.numpy(),1./n)
        paid=base+2488*n
    z=np.pad(z,((0,0),(0,-z.shape[1]%16))).astype('f')
    assert z.flags.c_contiguous and z.shape[0]==12
    return z,n,paid

def evaluate_lattice(w,l):
    z,n,paid=l
    assert w.dtype==np.float32 and w.flags.c_contiguous
    return lattice_fn()(w.ctypes.data,z.ctypes.data,z.shape[1])
