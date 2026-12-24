"""Dethroning signal: raise input t from below both other leaders to above them. How far does the old leader gain on the old runner-up?"""
import os; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path[:0]=["runs/99bc2c6a96e4b5be","/tmp/lh"]; import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.special import ndtr,ndtri
from feat import run
def signal(W,N=512,seed=9):
    g=np.random.default_rng(seed); out=[]
    P=[]
    for t in range(2,10):
        x=g.standard_normal((N,10)); o=np.delete(np.arange(10),t); y=x[:,o]; q=y.argsort(1); a,b=o[q[:,-1]],o[q[:,-2]]; M,S=y.max(1),np.sort(y,1)[:,-2]
        hi=-ndtri(g.random(N)*ndtr(-M)); lo=ndtri(g.random(N)*ndtr(S)); w=np.minimum(ndtr(-M),ndtr(S)); w/=w.sum()
        xh,xl=x.copy(),x.copy(); xh[:,t]=hi; xl[:,t]=lo; P.append((np.r_[xh,xl],np.r_[a,a],np.r_[b,b],w))
    r=np.arange(2*N)
    for w in np.array_split(W,max(1,len(W)//96)):
        D=[];H=[];L=[]
        for x,a,b,p in P:
            z=run(w,x); d=z[:,r,a]-z[:,r,b]; rms=z.std((1,2))[:,None]; hi,lo=d[:,:N]/rms,d[:,N:]/rms
            D.append((hi-lo)@p); H.append(hi@p); L.append(lo@p)
        out.append(np.stack([np.stack(D,1),np.stack(H,1),np.stack(L,1)],1))
    return np.concatenate(out)            # model, (change, after high, after low), position
if __name__=="__main__":
    from read import load,late
    rank=lambda v:np.argsort(np.argsort(v))*1.; sp=lambda u,v:np.corrcoef(rank(u),rank(v))[0,1]
    T=np.load("/tmp/lh/T.npy"); Z=[np.load(f"/tmp/lh/states/{n}.npz") for n in range(192)]; job={f"1536 at {t}":np.concatenate([z["S"][:,a,0] for z in Z]) for a,t in enumerate((0,512,1024,2048,4096))}; y={k:-T for k in job}
    for j in (59,98,108): S,acc=load("/tmp/lh/fam",j); job[f"family {j}"]=S[:,0]; y[f"family {j}"]=late(acc)
    with ProcessPoolExecutor(7) as ex: R=dict(zip(job,ex.map(signal,job.values())))
    np.savez("/tmp/lh/seed.npz",**{k.replace(" ","_"):v for k,v in R.items()})
    np.set_printoptions(precision=2,suppress=True,linewidth=170)
    for k,v in R.items():
        d=v[:,0]; print(f"{k:14s} mean dethroning signal {d.mean():+.3f} (sd {d.mean(1).std():.3f}) | rank corr with doing well: average {sp(d.mean(1),y[k]):+.2f}, by position 2..9 {np.array([sp(d[:,t],y[k]) for t in range(8)])} | after high {sp(v[:,1].mean(1),y[k]):+.2f} after low {sp(v[:,2].mean(1),y[k]):+.2f}")
