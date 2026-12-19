"""Sensitivity to common evaluation rows. Resample identical blocks for every network."""
import sys

import numpy as np

from triples import COUNT,DEN,TARGET,Results,center,digest,groups,hidden,normal,weights

BLOCK=1024


def blocks(w,x,t):
    a,r,o=w
    d8=hidden(w,x[:,:8])@r.T
    d9=np.maximum(d8+x[:,8,None]*a,0)@r.T
    s=d9+x[:,9,None]*a
    h=np.maximum(s,0)
    z=center(h@o.T)
    rows=[(z*z).sum(1)]
    for j,ref in enumerate((np.maximum(d8,0)@r.T+x[:,9,None]*a,d9)):
        q=t[:,j]/DEN[j]
        y=TARGET[z.argmax(1)]
        for value in (z-np.maximum(ref,0)@o.T,y,(s-ref)@o.T/2):
            rows.append((q*value).sum(1))
    return np.array(rows).reshape(7,-1,BLOCK).mean(2)


def metrics(v,idx):
    # v: resample, start, arm, statistic
    def avg(u):
        return np.take_along_axis(u,idx,axis=1).mean(1)
    rms,i,j,l,k,m,g=v.transpose(3,0,1,2)
    a,b=i/rms**.5,k/rms**.5
    def did(x,y):
        d=x-y
        return avg(d[:,:,3]-d[:,:,2])/2
    u=avg(i[:,:,1]+k[:,:,1])
    return np.column_stack([avg((a[:,:,1]+b[:,:,1])-(a[:,:,0]+b[:,:,0]))/2,
                            did(a,b),did(j,m),1-avg(i[:,:,2]+k[:,:,3])/u,
                            1-avg(l[:,:,1])/avg(i[:,:,1]),avg(g[:,:,1])])


def run(small):
    x=np.vstack([normal(g,65536) for g in (1926001,1926002)])
    if small:
        x=x[:BLOCK*8]
    t=groups(x)
    tags=('N1024','N4096','D94096','D104096')
    n=2 if small else COUNT
    data=[]
    for i in range(n):
        row=[]
        for tag in tags:
            w=weights(i,tag)
            row.append(np.hstack([blocks(w,x[j:j+8192],t[j:j+8192]) for j in range(0,len(x),8192)]))
        print('blocks',i,digest(*row))
        data.append(row)
    data=np.array(data)
    m=data.shape[-1]
    shape=data.shape[:-1]
    y=data.mean(-1)
    point=metrics(y[None],np.arange(n)[None])[0]
    b=Results(n)
    fixed,joint=[],[]
    rng=np.random.default_rng(1929001)
    for idx in np.array_split(b.draws,40):
        fixed.append(metrics(np.broadcast_to(y,(len(idx),*shape)),idx))
        choices=rng.integers(m,size=(len(idx),m))
        bar=np.bincount((choices+np.arange(len(idx))[:,None]*m).ravel(),minlength=m*len(idx))
        resampled=(bar.reshape(len(idx),m)/m@data.reshape(-1,m).T).reshape(len(idx),*shape)
        joint.append(metrics(resampled,idx))
    for j,key in enumerate(('rise','Z.did','choice.did','ownLoss','V9.share','L10.null')):
        for kind,dist in (('fixed',fixed),('joint',joint)):
            lo,hi=np.quantile(np.vstack(dist)[:,j],[.025,.975])
            print('panels',kind,key,n,m,point[j],lo,hi)


if __name__=='__main__':
    run('check' in sys.argv)
