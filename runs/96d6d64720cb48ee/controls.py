"""Direct shifted Sobol and exact x integration over points. These use histories."""
import sys,time
from functools import lru_cache
import numpy as np
from scipy.stats import qmc
from law import TMP,model,contexts,rng,iid,physical
from predict import forecast
from reference import choices,sweep
from panel import C,J,path,sha

BUDGETS=('six','two','full','shadow','cheap')
FIXED=(16,64,256,1024)
ROW=2880+7*180+7
LINE=18000


@lru_cache
def base():
    return qmc.Sobol(7,scramble=False,rng=rng(5665999)).random_base2(16)


def compare(w,ctx,budget,seed):
    n=len(ctx)
    g=rng(seed)
    shift=g.random((n,7))
    size=np.maximum(1,np.floor(budget/ROW).astype(int))
    cap=np.full((n,len(FIXED)),FIXED)
    size=np.column_stack((size,cap))
    lines=np.maximum(1,np.floor(budget/LINE).astype(int))
    values=np.empty_like(size,dtype=float);live=np.empty_like(lines,dtype=float)
    assert n%8==0 and size.max()>=lines.max()
    for l in range(0,n,8):
        sub=slice(l,l+8)
        block=ctx[sub]
        r=int(np.ceil(size[sub].max()/64))*64
        assert r<=len(base())
        u=(base()[None,:r,:]+shift[sub,None,:])%1.
        rows=iid(block,u)
        x=np.ascontiguousarray(rows.transpose(2,0,1))
        v=choices(w,x)[0]
        answer=np.where(rows[:,:,9]>block[:,0,None],block[:,3,None],
                        np.where(rows[:,:,9]>block[:,1,None],9,block[:,4,None]))
        val=(v==answer).cumsum(1)
        values[sub]=np.take_along_axis(val,size[sub]-1,1)/size[sub]
        part=np.ascontiguousarray(rows[:,:lines[sub].max(),:9])
        f=sweep(w,block,part)
        live[sub]=np.take_along_axis(f.cumsum(1),lines[sub]-1,1)/lines[sub]
    return dict(direct=values,live=live,n_direct=size,n_live=lines)


def order(w,ctx,seed,n=24):
    # iid lower data and an independent shuffle conditional on the same multiset
    # and the first k lower identities. The label is fixed for every x10.
    g=rng(seed)
    u=g.random((len(ctx),n,7));a=u[:,:,:6]
    samples=[u,g.random(u.shape)]
    index=np.argsort(-a,axis=2)
    vals=np.take_along_axis(a,index,axis=2)
    for k in [0,1,2,3]:
        p=index.copy()
        shuffled=g.random(p[:,:,k:].shape).argsort(axis=2)
        p[:,:,k:]=np.take_along_axis(p[:,:,k:],shuffled,2)
        v=u.copy();np.put_along_axis(v[:,:,:6],p,vals,axis=2)
        samples.append(v)
    x=iid(ctx,np.concatenate(samples,axis=1))
    f=sweep(w,ctx,np.ascontiguousarray(x[:,:,:9])).reshape(len(ctx),len(samples),n)
    v=.5*(f[:,1:]-f[:,:1])**2
    z=x.reshape(len(ctx),len(samples),n,10)[:,:,:,:9]
    assert np.all(np.sort(z[:,2:])==np.sort(z[:,:1]))
    for j in range(2,6):
        assert np.all(z[:,j].argsort()[:,:,::-1][:,:,:j+1]==z[:,0].argsort()[:,:,::-1][:,:,:j+1])
    pairs=[]
    for j in [2,3,4,5]:
        i,h=np.unravel_index(v[:,j-1].argmax(),v[:,j-1].shape)
        pairs.append(np.r_[i,h,f[i,[0,j],h],z[i,0,h],z[i,j,h]])
    return dict(order=v.mean(2),witness=np.array(pairs))


def run(b,j,pilot=False):
    if pilot:
        w=model(b,22,5660000)[1];ctx=contexts([5660091,b],8)
        p=forecast(w,ctx,'six')[1][:,:6].sum(1)
        budget=np.column_stack([p,p*.6,p*.8,p*.18,p*.03])
        return compare(w,ctx,budget,[5660092,b])|order(w,ctx,[5660093,b])
    w=model(b,j)[1];ctx=contexts([5662000+b,j],C)
    with np.load(path(b,j)) as v:
        budget=np.stack([v['c1'+key][:,:6].sum(1) for key in BUDGETS],axis=1)
    return compare(w,ctx,budget,[5665000+b,j])|order(w,ctx,[5666100+b,j])


def batch():
    for j in range(J):
        for b in range(6):
            t=time.process_time();x=run(b,j)
            np.savez(TMP/f'c{b}_{j}.npz',**x)
            print('controls',b,j,sha(x),time.process_time()-t,flush=True)


def smoke():
    for b in [0,2]:
        t=time.process_time()
        x=run(b,0,True)
        print('price pilot',b,sha(x),time.process_time()-t)
        # Check actual last-step interval probability by an independent physical grid.
        from scipy.special import ndtri
        p=x['witness'][0]
        n=8192
        rows=np.column_stack((np.repeat(p[4:13][None,:],n,axis=0),ndtri((np.arange(n)+.5)/n)))
        v=(physical(model(b,22,5660000)[1],rows)==rows.argsort(1)[:,-2]).mean()
        print('fixed-prefix grid and exact',v,p[2])
        assert abs(v-p[2])<20/n


if __name__=='__main__':globals()[sys.argv[1]]()
