"""Post-hoc arithmetic reorganization, checked against all frozen forecasts."""
from score import *


@lru_cache
def fast():
    return kernel(ROOT/"reuse.cpp","reuse",(P,I,P,P,I,P,P),
                  "-march=native","-mprefer-vector-width=512","-fno-math-errno")


def estimate(w,c,compact):
    p=np.full((len(c),7,3),np.nan)
    work=np.zeros((len(c),4))
    z=cuts(c,4)
    fast()(ptr(w),len(c),ptr(c),ptr(z),compact,ptr(p),ptr(work))
    assert np.isfinite(p).all() and (work[:,0]>0).all()
    return p,work


def check():
    gen=rng(5400099)
    for b in range(6):
        w=read_model(b)+.002*gen.standard_normal(432)
        c=contexts(gen,80)
        pred,_,work=solve(w,c,MAIN)
        for k in (0,1):
            p,cost=estimate(w,c,k)
            print("dev reuse",b,k,abs(p-pred).max(),work[:,:3].sum()/cost[:,:3].sum())
            np.testing.assert_allclose(p,pred,atol=1e-8,rtol=0.)


def run():
    summaries=[]
    err=[]
    timings=[]
    charges=[]
    fast()
    for i,(b,j,s,w,c) in enumerate(models()):
        f=np.load(path("forecast",i))
        t=np.load(path("truth",i))
        halves=np.stack([cond(p,c) for p in t["ref"]])
        var=halves.mean(0)-halves.prod(0)
        stats=[]
        elapsed=[]
        differences=[]
        work=[]
        for kind in (0,1):
            start=time.perf_counter()
            p,cost=estimate(w,c,kind)
            elapsed.append((time.perf_counter()-start)/len(c))
            total=cost[:,:3].sum(1)
            diff=abs(p-f["p"][M])
            differences.append([diff.max(),np.count_nonzero(diff>1e-9)])
            mse=(cond(p,c)-halves).prod(0)
            stats.append([mse.mean(),*(np.mean(var/np.floor(total*mult/2880)) for mult in (1,1.25,1.5)),
                          total.mean(),var.mean()/np.floor(total.mean()/2880)])
            work.append(total)
        summaries.append(stats)
        timings.append(elapsed)
        err.append(differences)
        charges.append(work)
    a=np.array(summaries).reshape(6,DIRECTIONS,2,2,-1)
    cost=np.array(charges).reshape(6,DIRECTIONS,2,2,-1)
    times=np.array(timings)
    np.savez_compressed(CACHE/'reuse.npz',summary=a,work=cost.astype(int),errors=err)
    print("Exploratory reorganization over all primary contexts. Variants sparse tree, also reconstruct weighted-mean bin.")
    print("max probability difference from frozen s4, count >1e-9",np.max(err,axis=0)[:,0],np.sum(err,axis=0)[:,1])
    print("microseconds median",np.median(times,axis=0)*1e6)
    print("charge p50 p99 max",np.quantile(cost,[.50,.99,1],axis=(0,1,2,4)))
    print("sigma variant meancharge MSE/iid individual, x1.25, x1.5, at mean charge. Columns point, percentile 95, joint 95.")
    wc=rng(5408900).multinomial(DIRECTIONS,np.full(DIRECTIONS,1/DIRECTIONS),size=(NBOOT,6))
    draws=(wc.reshape(NBOOT,-1)@a.reshape(6*DIRECTIONS,-1)).reshape(NBOOT,2,2,-1)/(6*DIRECTIONS)
    raw=np.concatenate([a.mean((0,1))[None],draws],axis=0)
    ratio=raw[...,0,None]/raw[...,[1,2,3,5]]
    results=bands(np.moveaxis(ratio,0,-1))
    for s,sigma in enumerate(SCALES):
        for k in range(2):
            print(sigma,k,raw[0,s,k,4])
            for label,stats in zip(("reported","strict125","strict150","mean"),results[s,k]):
                print(label,fmt(stats))


if __name__=="__main__":
    (check if sys.argv[1]=="reusecheck" else run)()
