"""Truth uses direct float64 propagation and ordinary rank labels."""
from ctypes import c_void_p,c_int,CDLL
from functools import lru_cache
import sys,time
import numpy as np
from scipy.special import ndtr,ndtri
from law import TMP,model,contexts,rng,physical,iid
from panel import C,J,H,sha,path
from predict import bands,ptr


@lru_cache
def native():
    lib=CDLL(str(TMP/'physical.so'))
    v=c_void_p
    lib.hits.argtypes=[v,c_int,c_int,v,v]
    lib.intervals.argtypes=[v,c_int,c_int,v,v,v]
    lib.hits.restype=lib.intervals.restype=None
    return lib


def choices(w,x):
    assert x.dtype==np.float64 and x.flags.c_contiguous and x.shape[0]>=10
    n=x[0].size
    assert n%64==0 and n<2**26
    y=np.empty((x.shape[0]-9,*x.shape[1:]),np.uint8)
    native().hits(ptr(w),n,len(y),ptr(x),y.ctypes.data)
    return y


def sweep(w,ctx,x):
    assert x.shape[0]==len(ctx) and x.shape[-1]==9
    p=np.empty(x.shape[:-1])
    native().intervals(ptr(w),p.size,p.size//len(ctx),ptr(ctx),ptr(x),ptr(p))
    assert p.min()>-1e-10 and p.max()<1+1e-10
    return p


def free(ctx):
    idx=np.broadcast_to(np.arange(9),(len(ctx),9))
    mask=np.ones(idx.shape,bool)
    mask[np.arange(len(ctx))[:,None],ctx[:,3:].astype(int)]=False
    return idx[mask].reshape(-1,6)


def rows(ctx,u):
    n,h=u.shape[:2]
    a=ndtr(ctx[:,0,None])
    b=ndtr(ctx[:,1,None])
    low=ndtri(u[:,:,:6]*ndtr(ctx[:,2,None,None]))
    imax=low.argmax(2)
    cyclic=np.take_along_axis(low,(imax[:,:,None]+np.arange(6))%6,axis=2)
    second=cyclic[:,:,1:].argmax(2)+1
    x=np.empty((n,9,6,h))
    x[np.arange(n)[:,None],ctx[:,3:].astype(int)]=ctx[:,:3,None,None]
    idx=free(ctx)
    for q in range(6):
        x[np.arange(n)[:,None],idx,q]=cyclic[:,:,(np.arange(6)-q)%6].transpose(0,2,1)
    z=np.empty((12,n,6,h))
    z[:9]=x.transpose(1,0,2,3)
    z[9]=ndtri(b*u[:,:,6])[:,None]
    z[10]=ndtri(b+(a-b)*u[:,:,7])[:,None]
    z[11]=-ndtri((1-a)*u[:,:,8])[:,None]
    y=ctx[:,[4,3,3]].astype(int).T.copy()
    y[1]=9
    return z,y[:,:,None,None],second


def one(w,ctx,seed,h=H,verify=False):
    r=rng(seed)
    x,y,second=rows(ctx,r.random((len(ctx),h,9)))
    out=np.stack([choices(a,x) for a in w])
    good=out==y
    counts=good.sum(-1).transpose(0,2,3,1)
    if verify:
        assert np.array_equal(x[:9].argsort(axis=0)[-3:][::-1],
                              np.broadcast_to(ctx[:,3:].T[:,:,None,None],(3,len(ctx),6,h)))
        q=x[:9].argsort(axis=0)[-4]
        np.testing.assert_array_equal(q,np.broadcast_to(free(ctx)[:,:,None],q.shape))
        ordered=np.sort(x[:9],axis=0)
        assert np.all(ordered==ordered[:,:,:1])
        for i,l in enumerate(x[9:]):
            r=np.moveaxis(np.concatenate((x[:9],l[None])),0,-1)
            assert np.all(r.argsort(axis=-1)[...,-2]==y[i])
            for k,a in enumerate(w):
                assert np.array_equal(physical(a,r),out[k,i])
    # Count each second-largest offset in the ordered list of six free slots.
    conditional=np.stack([(good[1]*(second[:,None,:]==d)).sum(-1).transpose(1,2,0)
                          for d in range(1,6)],axis=2)
    exposure=np.stack([(second==d).sum(-1) for d in range(1,6)],axis=1)
    assert np.array_equal(conditional.sum(2),counts[1])
    change=np.stack(((good[0]&~good[1]),(~good[0]&good[1]),(~good[0]&~good[1]&(out[0]!=out[1]))))
    changes=change.sum(-1).transpose(0,2,3,1)
    result=dict(count=counts,second=conditional,exposure=exposure,changes=changes)
    return {k:np.asarray(a,dtype=np.uint16) for k,a in result.items()}


def reference(b,j):
    ctx=contexts([5662000+b,j],C)
    w=model(b,j)
    with np.load(path(b,j)) as a:
        assert np.array_equal(ctx,a['ctx']) and np.array_equal(w,a['w'])
    parts=[one(w,ctx,[5663000+b,j,h]) for h in range(2)]
    return {k:np.stack([p[k] for p in parts]) for k in parts[0]}


def batch(part=0,step=1):
    for j in range(int(part),J,int(step)):
        for b in range(6):
            t=time.process_time()
            z=reference(b,j)
            np.savez(TMP/f'r{b}_{j}.npz',**z)
            print('reference',b,j,sha(z),time.process_time()-t,flush=True)


def smoke():
    for b in [0,1,5]:
        ctx=contexts([5660095,b],8)
        w=model(b,2,5660000)
        t=time.process_time()
        z=one(w,ctx,[5660096,b],128,True)
        print('numpy tested decisions',2*3*8*6*128,sha(z),'cpu',time.process_time()-t)
        ctx=contexts([5660097,b],C)
        t=time.process_time();z=one(w,ctx,[5660098,b])
        print('speed 1 half',time.process_time()-t,'CPU s',sha(z),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
