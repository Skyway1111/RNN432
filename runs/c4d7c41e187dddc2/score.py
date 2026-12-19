"""Score complete models as independent clusters, resampling paired directions within base."""
from panel import *
import csv

NBOOT=20000
COLS=("mean","truth","bias","mse","fine","gate","iid","strict","cheap","raw","refvar",
      "work","mac","alg","integrals","sw","sec","early","other","mse_near","mse_wide",
      "mse_negative","mse_positive","model_cross","model_iid")


def extract(f,t):
    c=f["c"]
    mass=masses(c)
    pred=f["p"]
    y=np.stack([cond(p,c) for p in pred])
    halves=np.stack([cond(p,c) for p in t["ref"]])
    truth=halves.mean(0)
    err=y-truth
    refvar=np.diff(halves,axis=0)[0]**2/4
    var=truth-halves.prod(0)
    mse=err**2-refvar
    exact=t["ref"].mean(0)
    ferrors=(pred-t["ref"][0])*(pred-t["ref"][1])
    fine=(ferrors*mass).sum((2,3))
    gate=np.zeros_like(mse)
    gate[:6]=((f["g"]-t["active"][0])*(f["g"]-t["active"][1])).mean(2)
    charge=f["cost"]
    work=charge[:,:,:3].sum(2)
    # Both estimators coincide outside the early split.
    first=np.minimum(c[:,:2].min(1)[:,None],free_slots(c))
    early=(first>=2)&(c[:,5,None]>0)
    early_mse=(ferrors*mass*early[:,:,None]).sum((2,3))
    np.testing.assert_allclose((f["p"][M]-f["p"][2])[~early],0,atol=1e-12)
    same=np.minimum(c[:,3]-c[:,4],c[:,4]-c[:,5])<.1
    minus=c[:,5]<0
    def avg(v): return np.broadcast_to(v,mse.shape).mean(1)
    summary=np.stack([
        avg(y),avg(truth),avg(err),avg(mse),avg(fine),avg(gate),
        avg(var/np.floor(work/2880)),avg(var/np.floor(1.5*work/2880)),
        avg(var/np.floor(work/(.8*2880))),avg(err**2),avg(refvar),avg(work),
        *[avg(charge[:,:,k]) for k in range(4)],f["times"]/len(c),avg(early_mse),avg(fine-early_mse),
        avg(mse*same),avg(mse*~same),avg(mse*minus),avg(mse*~minus),
        (y.mean(1)-halves[0].mean())*(y.mean(1)-halves[1].mean()),
        avg(var/np.floor(work/2880))/len(c)],axis=1)
    info=dict(c=c,truth=halves,est=y,gate=gate[:6],fine=fine,mac=work,negative=minus,near=same,
              early=early,cut=f["cut"],stage=((f["g"]-t["active"][0])*(f["g"]-t["active"][1])).reshape(6,len(c),10,16).mean((1,3)),
              fine_main=f["p"][M],ref=t["ref"]*HALF)
    assert np.all(np.isfinite(summary))
    return summary,info


def resample(a):
    g=rng(5407000)
    a=a.reshape(len(NETS)*DIRECTIONS,-1)
    counts=np.zeros((NBOOT,len(NETS)*DIRECTIONS))
    for b in range(len(NETS)):
        counts[:,b*DIRECTIONS:(b+1)*DIRECTIONS]=g.multinomial(DIRECTIONS,np.full(DIRECTIONS,1/DIRECTIONS),size=NBOOT)
    weights=np.vstack([np.ones(counts.shape[1]),counts])/counts.shape[1]
    return (weights@a).reshape(-1,2,len(METHODS),len(COLS))


def bands(res):
    # First column is the original, subsequent are bootstrap means/ratios.
    se=res[...,1:].std(-1,ddof=1)
    mu=res[...,0]
    lo,hi=np.quantile(res[...,1:],[.025,.975],axis=-1)
    t=np.abs(res[...,1:]-mu[...,None])/np.maximum(1e-14,se[...,None])
    scale=np.quantile(t.reshape(-1,NBOOT).max(0),.95)
    return np.stack([mu,lo,hi,mu-scale*se,mu+scale*se],axis=-1)


def fmt(x):
    return " ".join(f"{v:.8g}" for v in np.ravel(x))


def score():
    print("CONDITIONAL STUDY")
    print("PCG64 noise 5401000+b directions 0..23, sigma .002 .004 paired. Context (5402000+b,j), 96 iid sorted rows per direction.")
    print("Reference (5403000+b,j,s,half), 256 fresh draws per (context,fourth slot,arrival band,half), FP64.")
    print("Controls (5405000+b,j,s,method index), unscrambled Sobol with independent random shifts per cell.")
    print("Methods",METHODS,"main",MAIN)
    stats=[]
    data=[]
    weight_hash=hashlib.sha256()
    for index,(b,j,s,w,c) in enumerate(models()):
        with np.load(path('forecast',index)) as f, np.load(path('truth',index)) as t:
            f,t=dict(f),dict(t)
        for key,a in [("w",w),("c",c)]:
            np.testing.assert_array_equal(f[key],a)
        weight_hash.update(w.tobytes())
        row,info=extract(f,t)
        stats.append(row)
        data.append(info)
    print("ordered W bytes SHA256",weight_hash.hexdigest())
    dims=(len(NETS),DIRECTIONS,2)
    a=np.stack(stats).reshape(*dims,len(METHODS),-1)
    d={k:np.stack([z[k] for z in data]).reshape(*dims,*data[0][k].shape) for k in data[0]}
    # Full-precision model summaries, per-context estimates and main stratum outcomes.
    archive={k:v.astype(np.float32) for k,v in d.items() if k in ("est","fine_main","gate","mac")}
    archive.update(c=d["c"][:,:,0],ref=d["ref"].astype(np.uint16),methods=METHODS)
    np.savez_compressed(CACHE/"per_context.npz",**archive)
    with open(CACHE/"models.csv","w") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["base","direction","sigma","method",*COLS])
        for (b,j,s,m),_ in np.ndenumerate(a[...,0]):
            writer.writerow([NETS[b],j,SCALES[s],METHODS[m],*a[b,j,s,m]])
    print("Pooled cross-half averages by noise, 6 equally weighted fixed bases, 24 directions/base. No exclusions.")
    print("sigma method",*COLS)
    mean=a.mean((0,1))
    for s,sigma in enumerate(SCALES):
        for m,name in enumerate(METHODS):
            print(sigma,name,fmt(mean[s,m]))
    print("Paired PCG64 5407000 stratified direction bootstrap",NBOOT,
          "draws. Columns point, percentile low high, joint low high (max abs standardized error).")
    res=resample(a)
    def get(name,m=M): return res[:,:,m,COLS.index(name)].T
    def rmse(m): return np.sqrt(np.maximum(0,get("mse",m)))
    mse=get("mse")
    main={"MSE/rank":mse/get("mse",0),"bias":get("bias"),"RMSE":rmse(M),
          "gateMSE/rank":get("gate")/get("gate",0),"MSE/iid":mse/get("iid")}
    second={"MSE/no-sign":mse/get("mse",2),"MSE/tangent":mse/get("mse",3),
            "MSE/s2":mse/get("mse",4),"MSE/point":mse/get("mse",7),
            "MSE/live":mse/get("mse",9),"MSE/strict":mse/get("strict"),"MSE/cheap":mse/get("cheap"),
            "gateRMSE":np.sqrt(np.maximum(0,get("gate"))),"stratumRMSE":np.sqrt(np.maximum(0,get("fine"))),
            "MSE/sign-split-cells-vs-unsplit":get("early")/get("early",2),
            "MSE/s2-iid":get("mse",4)/get("iid",4),
            "MSE/s2-point":get("mse",4)/get("mse",6),"MSE/s2-live":get("mse",4)/get("mse",8)}
    for label,group in [("primary",main),("secondary",second)]:
        limits=bands(np.stack(list(group.values())))
        for i,name in enumerate(group):
            for s,sigma in enumerate(SCALES):
                print(label,sigma,name,fmt(limits[i,s]))
    print("By base. 95% percentile intervals over direction clusters, no multiplicity correction")
    print("sigma base mainRMSE bias main/rank main/sobol main/live gateRMSE main/iid [lo,hi] s2/iid [lo,hi]")
    for b,base in enumerate(NETS):
        gen=rng(5407001+b)
        freq=gen.multinomial(DIRECTIONS,np.full(DIRECTIONS,1/DIRECTIONS),size=NBOOT)
        for s,sigma in enumerate(SCALES):
            v=a[b,:,s]
            u=v.mean(0)
            risk=u[M,3]
            row=[np.sqrt(max(risk,0)),u[M,2],risk/u[0,3],risk/u[7,3],risk/u[9,3],np.sqrt(max(0,u[M,5]))]
            for m in (M,4):
                draws=(freq@v[:,m,3])/(freq@v[:,m,6])
                row.extend([u[m,3]/u[m,6],*np.quantile(draws,[.025,.975])])
            print(sigma,base,fmt(row))
    print("Observed individual absolute errors versus pooled noisy references. q50 q90 q99 max, plus sign.")
    for s,sigma in enumerate(SCALES):
        truth=d["truth"][:,:,s].mean(2)
        for m,name in enumerate(METHODS):
            e=d["est"][:,:,s,m]-truth
            print("tails",sigma,name,fmt(np.quantile(abs(e),[.5,.9,.99,1.])),(e>0).mean())
        mainerr=d["est"][:,:,s,M]-truth
        for index in np.argsort(-abs(mainerr).ravel())[:5]:
            b,j,h=np.unravel_index(index,mainerr.shape)
            print("worst",sigma,NETS[b],j,h,fmt(d["c"][b,j,s,h]),"estimate/reference/rank",
                  fmt([d["est"][b,j,s,M,h],truth[b,j,h],d["est"][b,j,s,0,h]]))
        print("gate RMSE by time",sigma)
        for m in (0,2,3,4,5):
            print(METHODS[m],fmt(np.sqrt(np.maximum(0,d["stage"][:,:,s,m].mean((0,1))))))
        early=d["early"][:,:,s]
        print("Sign-split mass",early.mean(),"main, unsplit corrected stratum MSE in those cells",
              fmt(mean[s,[M,2],COLS.index("early")]/early.mean()))
        for kind,field in (("either gap <.1","near"),("U<0","negative")):
            mask=d[field][:,:,s]
            print(kind,mask.mean(),"main raw RMSE inside/outside",fmt([np.mean(mainerr[mask]**2)**.5,np.mean(mainerr[~mask]**2)**.5]))
        for k in range(2):
            cut=d["cut"][:,:,s,k]
            print("live budget",k,"truncated",int((cut<0).sum()),"of",cut.size,"max omitted rounds",int(-cut.min()))
    print("Warm times per context in us, native CPU + Python preparation. Median, p10, p90 by model excluding first model.")
    for m,name in enumerate(METHODS):
        v=a[...,m,COLS.index("sec")].ravel()[1:]*1e6
        print(name,fmt(np.quantile(v,[.5,.1,.9])))
    print("Cost across contexts, main and fast: q0 50 90 99 100 MAC equivalents")
    for m in (M,4):
        print(METHODS[m],fmt(np.quantile(d["mac"][:,:,:,m],[0,.5,.9,.99,1])))
    print("Timing-free summary SHA256",digest(np.delete(a,COLS.index("sec"),axis=-1)))
    print("No context is reused between independent directions. Reference correction excludes bootstrap uncertainty over new training starts.")


if __name__=="__main__":
    score()
