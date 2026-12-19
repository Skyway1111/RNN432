"""Independent conditional diagnostics on development starts."""
import sys
import time
import numpy as np
from scipy.special import ndtr, ndtri
from common import CACHE, STREAM, classify, load, panel, save
import flow
from explore import aux


def axes(f):
    u,v,r,up=f[:,10:14].astype(int).T
    rows=np.arange(2*len(f))//2
    right=np.arange(len(rows))%2
    q=np.where(right,v[rows],u[rows])
    p=np.where(up[rows],np.where(right,u[rows],v[rows]),r[rows])
    k=np.where(up[rows],r[rows],np.where(right,u[rows],v[rows]))
    return rows,p,q,k


def physical(f,rows,p,q,s):
    x=f[rows,:10].astype('d')
    i=np.arange(len(p))
    m=x[i,p]; v=x[i,q]
    z=(2*m+v)/np.sqrt(5)
    t=(-ndtri(ndtr(-z)*s)-z)/np.sqrt(5)
    x[i,p]+=2*t; x[i,q]+=t
    return x


def calc(m=128,n=32,levels=32):
    t=time.process_time()
    f,r=flow.layout(m)
    inp=panel(2340000)[:,:n]
    axes0=axes(f)
    n0=len(axes0[0])
    hits=np.zeros((2,n,2,n0),np.int16)
    for ix in np.ndindex(2,n):
        for h in range(2):
            rng=STREAM([2340003,*ix,h])
            for j in range(0,levels,4):
                u=(rng.uniform(size=(4,n0))+np.arange(j,j+4)[:,None]).ravel()/levels
                x=physical(f,*(np.tile(a,4) for a in axes0[:3]),u)
                p,q,_,_=classify(inp[ix], x.T.copy())
                np.testing.assert_array_equal(q,np.tile(axes0[2],4))
                hits[(*ix,h)] += (p==q).reshape(4,n0).sum(0)
        if (ix[1]+1)%8==0:
            print(ix, round(time.process_time()-t,2), flush=True)
    save(CACHE/f'path-{m}-{n}.npz', hits=hits, levels=levels)
    z=aux(f)[:,3].repeat(2).astype('d')
    ref=hits.mean(2)@z/z.sum()/levels
    a=load(CACHE/'dev192.npz')
    e=a['hits'][:,:n].sum(2)/a['n']
    print('physical outer bias, rms, iid-normalized x10k per face',
          (ref-e).mean(1),np.sqrt(np.square(ref-e).mean(1)),
          np.square(ref-e).mean(1)/((e*(1-e)).mean(1)*2880/(1e4*len(f))))


if __name__=='__main__':
    calc(*map(int,sys.argv[1:]))
