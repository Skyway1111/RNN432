"""Does the fixed conditional projection have an error even with exact outer integration?"""
from reuse import *

COUNT=12
C=512
N=32


def panel(check=False):
    for b in range(1 if check else 6):
        gen=rng(5409901 if check else 5409910+b)
        for j in range(1 if check else COUNT):
            c=contexts(rng(5409902 if check else 5409920+b,j),32 if check else C)
            noise=gen.normal(size=432)
            for s,sigma in enumerate(SCALES):
                yield b,j,s,read_model(b)+sigma*noise,c


def predict(w,c):
    p,charges=estimate(w,c,0)
    rank=solve(w,c,"rank")[0]
    return np.stack([cond(p,c),cond(rank,c),charges[:,:3].sum(1)])


def reference(w,c,key):
    gen=rng(*key)
    p=np.concatenate([sample(w,u,N,gen,gates=False)[0] for u in np.array_split(c,len(c)//32)])
    return cond(p,c)


def ustat(v):
    n=v.shape[-1]
    return (v.sum(-1)**2-(v*v).sum(-1))/(n*(n-1))


def test():
    for b,j,s,w,c in panel(True):
        v=predict(w,c)
        r=reference(w,c,(5409903,s))
        e=v[0]-r
        explicit=np.outer(e,e)[~np.eye(len(e),dtype=bool)].mean()
        np.testing.assert_allclose(ustat(e),explicit,atol=1e-16)
        print("bias U-statistic smoke",s,explicit,v[2].mean())


def forecast_bias():
    stack=[]
    start=time.perf_counter()
    for i,(_,_,_,w,c) in enumerate(panel()):
        stack.append(predict(w,c))
        if (i+1)%24==0:
            print("bias forecast",i+1,time.perf_counter()-start)
    data=np.stack(stack)
    np.save(CACHE/"bias.npy",data)
    print("bias forecast SHA256",digest(data))


def validate_bias():
    data=np.load(CACHE/"bias.npy")
    refs=[]
    for b,j,s,w,c in panel():
        refs.append(reference(w,c,(5409930+b,j,s)))
    ref=np.stack(refs)
    v=ref.mean(1)-ustat(ref)
    delta=data[:,:2]-ref[:,None]
    points=np.column_stack([v,ustat(delta),delta.mean(-1),data[:,2].mean(1)])
    points=points.reshape(6,COUNT,2,-1)
    np.savez_compressed(CACHE/"bias.npz",stats=points)
    g=rng(5409940)
    freq=g.multinomial(COUNT,np.full(COUNT,1/COUNT),size=(NBOOT,6))
    draw=(freq.reshape(NBOOT,-1)@points.reshape(6*COUNT,-1)).reshape(NBOOT,2,-1)/(6*COUNT)
    raw=np.concatenate([points.mean((0,1))[None],draw])
    print("Fixed-closure diagnostic. New PCG64 5409910+b W, 5409920+b,j contexts, 5409930+b,j,s references. Two scales, six bases, 12 paired directions, 512 contexts, 21*32 FP64 outcomes each.")
    print("Within-model average of products of distinct context errors estimates squared bias under exact outer integration. U-statistic includes negative models.")
    a,s4,rank,mean_main,mean_rank,cost=np.moveaxis(raw,2,0)
    assert (s4>0).all()
    values=np.stack([s4,rank,mean_main,mean_rank,a*2880/s4,s4/a*(240*cost/2880),s4/rank])
    ci=bands(np.moveaxis(values,1,-1))
    print("paired PCG64 5409940 bootstrap. Estimate p025 p975 joint low high.")
    for s,sigma in enumerate(SCALES):
        for k,name in enumerate(("shadow_squared_bias","rank_squared_bias","shadow_bias","rank_bias",
                                 "iid_break_even_MAC","bias_vs_iid_240_mean_charges","shadow_vs_rank_squared_bias")):
            print(sigma,name,fmt(ci[k,s]))
        print("scale",sigma,"negative estimates retained",np.sum(points[:,:,s,1]<0),"of",6*COUNT)
        print("base mean signed bias, squared bias, full Bernoulli variance, mean conditional work")
        for b in range(6):
            print(NETS[b],fmt(points[b,:,s].mean(0)[[3,1,0,5]]))


if __name__=="__main__":
    globals()[sys.argv[2]]()
