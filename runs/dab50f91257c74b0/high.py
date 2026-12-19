"""High-cap conditional audit. Regenerate rays only if the committed pre-truth hash matches."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr,ndtri
import gap

from common import ROOT,STREAM,dev,read,sha,weights,write
from direct import classify
from forecast import anchor,rays

CAP=100_000_000
K=16


def forecast(w):
    f,r,_,_,_=rays(CAP)
    vector=[]
    costs=[]
    for mode,limit in ((gap.PRIMARY,CAP),(gap.NO_SPLIT,CAP),(gap.NO_SPLIT,1_900_000_000)):
        y,c,z=gap.predict(gap.pack(w),f,r,limit,mode,True)
        assert abs(y-z.mean())<1e-11
        vector.append(z)
        costs.append(c[0])
        if limit>CAP:
            assert not c[3] and not c[4]
    vector.append(anchor(w,CAP))
    return np.stack(vector),costs


def conditional(w,seed):
    f,_,p,q,_=rays(CAP)
    n=len(q)
    rng=STREAM(seed)
    a=f[:,:10].repeat(2,axis=0)
    row=np.arange(n)
    tail=np.stack([ndtr(-a[row,p]),ndtr(-a[row,q])],1)
    data=[]
    for start in range(0,n,1024):
        end=min(n,start+1024)
        x=a[start:end].repeat(K,axis=0)
        v=(np.arange(K)+rng.random((end-start,K)))/K
        for j,slot in enumerate((p,q)):
            val=-ndtri(tail[start:end,j,None]*v**((2-j)/3))
            x[np.arange(len(x)),slot[start:end].repeat(K)]=val.ravel()
        y,tag,_,_=classify(w.flat(),np.ascontiguousarray(x.T))
        assert np.array_equal(tag,q[start:end].repeat(K))
        data.append((y==tag).reshape(-1,K).sum(1))
    return np.concatenate(data)/K


def summarize(w,seed,digest):
    pred,_=forecast(w)
    assert sha(pred)==digest
    a=np.stack([conditional(w,[seed[0],seed[1],h]) for h in range(2)])
    _,_,p,_,_=rays(CAP)
    group=2*pred[-1].astype(int)+(p==9)
    size=np.bincount(group,minlength=6)
    raw=pred[:3,None]-a[None]
    means=np.stack([[np.bincount(group,weights=v,minlength=6)/len(group) for v in arr] for arr in raw])
    second=np.array([np.bincount(group,weights=t[0]*t[1],minlength=6)/len(group) for t in raw])
    return size,means,second,a.mean(1)


def main(mode):
    if mode=="dev":
        w=dev()
        y,_=forecast(w)
        size,means,_,a=summarize(w,[2255010,0],sha(y))
        np.testing.assert_allclose(means.sum(-1)+a,y[:3].mean(1)[:,None]+np.zeros(2),atol=1e-13)
        print("sizes",size,"CPU",process_time())
        return
    if mode=="freeze":
        previous=read(ROOT/"pred01.npz")
        hashes=[]
        values=[]
        costs=[]
        for i in range(192):
            pred,work=forecast(weights(1,i))
            hashes.append(sha(pred))
            values.append(pred[:3].mean(1))
            costs.append(work)
            np.testing.assert_allclose(values[-1][:2],previous["table"][i,7,2:4,0],atol=1e-12,rtol=0)
            np.testing.assert_array_equal(work[:2],previous["table"][i,7,2:4,1])
        write(ROOT/"high.npz",hashes=np.array(hashes),values=np.array(values),cost=np.array(costs))
    else:
        frozen=read(ROOT/"high.npz")
        rows=[]
        for i in range(192):
            rows.append(summarize(weights(1,i),[2244010,i],frozen["hashes"][i]))
            if i%16==15:
                print(i+1,process_time(),flush=True)
        v=dict(zip(("size","means","second","truth"),map(np.stack,zip(*rows))))
        write(ROOT/"rays.npz",**v)
    print("CPU",process_time())


if __name__=="__main__":
    main(sys.argv[1])
