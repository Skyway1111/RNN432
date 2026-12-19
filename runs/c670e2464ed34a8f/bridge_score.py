"""Paired per-start evaluation of label-free radial pressure in four larger sizes."""
import argparse
import numpy as np

from bridge import BRANCH,MODELS,TWIN_STOPS,SHAPES
from bridge_run import AGES,READOUT,gather,TMP,seal
from score import Stat,agree,ratio,by_start


def scaled(test,delta,truth):
    alt=np.zeros_like(delta)
    for parity in (False,True):
        idx=test==parity
        A=delta[~idx]
        alpha=(A*truth[~idx]).sum()/(1e-80+(A*A).sum())
        alt[idx]=alpha*delta[idx]
    return alt


def summary(A,B):
    return (ratio(A,B),agree(A,B).mean(),((A*B).sum()/np.sum(B*B)))


def f1(S,rows,name,wrong=False):
    c=rows[:,READOUT.index(name)]
    numer=(7 if wrong else 5)
    if wrong:
        return S.stats(c[:,7])/S.stats(c[:,6])
    return 2*S.stats(c[:,numer])/(S.stats(c[:,3])+S.stats(c[:,4]))


def registration(S,d,n,age,h,A,mdl,obs,counts,results):
    print("P6–P8 and secondary endpoints at +64")
    key=(d,n,age)
    D=mdl["full"]
    sign=agree(D,A)
    results[key]={}
    results[key]["sign"]=sign.mean(1)
    S.mean("P6 full R sign",sign,**({"lo":.78 if age==4096 else .73}
                if (d,n)==(16,10) else {"lo":.70} if (d,n,age)==(4,3,4096) else {}))
    sq=lambda x:(x*x).sum(-1)
    rev=D*mdl["raw"]<0
    primary=key==(16,10,4096)
    gain={"raw":.15,"uniform":.10,"top":.07}
    for name in ("raw","uniform","top","gain","moment","cubic"):
        S.mean("P6 sign gain vs "+name,sign-agree(mdl[name],A),
               **({"lo":gain[name]} if primary and name in gain else {}))
    S.mean("predicted sign reversal mass",rev)
    S.div("P6 reversed sign accuracy",rev*sign,rev,**({"lo":.71} if primary else {}))
    S.mse("P6 R MSE / zero",D,A,**({"hi":.45} if primary else {}))
    S.corr("contrast Pearson r",D,A)
    for name in ("R","X"):
        S.mse("predicted "+name+" vs "+name+" branch",mdl[name],obs[name])
        S.mean("predicted "+name+" signs vs "+name,agree(mdl[name],obs[name]))
    for name,target in (("m",.10),("v",.70),("norm",.55)):
        S.mse("P7 arm "+name+" MSE",obs[name],A,**(({"hi":target} if name=="m" else {"lo":target}) if primary else {}))
    S.div("P7 R+X energies / full",sq(obs["R"])+sq(obs["X"]),sq(A),
          **({"lo":1.25} if primary else {}))
    S.div("cross term 2R.X / full",2*(obs["R"]*obs["X"]).sum(1),sq(A))
    S.mse("R+X superposition vs A",obs["R"]+obs["X"],A)
    S.mean("R vs X opposition mass",obs["R"]*obs["X"]<0)
    results[key]["energy"]=(sq(obs["R"])+sq(obs["X"]),sq(A))
    S.show("P7 changed answers F1",f1(S,counts,"f_full"),**({"lo":.24} if primary else {}))
    S.show("P7 F1 full minus initial",f1(S,counts,"f_full")-f1(S,counts,"f_raw"),
           **({"lo":.12} if primary else {}))
    S.show("exact new error recall",f1(S,counts,"f_full",True))
    S.show("P7 m-only F1",f1(S,counts,"m"),**({"lo":.70} if primary else {}))
    gt=f1(S,counts,"gain")-f1(S,counts,"top")
    S.show("P8 gain minus top F1",gt,**({"lo":.08} if primary else {"hi":-.04} if key==(16,3,4096) else {}))
    results[key]["cubic"]=f1(S,counts,"cubic")
    results[key]["gt"]=gt
    S.show("P8 cubic F1",results[key]["cubic"],**({"lo":.80} if key==(16,10,1024) else {}))


def detail(S,d,n,age,seeds,raw,pred,counts,results):
    print("\nsize",d,n,"age",age,"roots",len(seeds))
    R=slice(d,d*(d+1))
    diff=raw-raw[:,:,BRANCH.index("B"):BRANCH.index("B")+1]
    target=diff[:,:,BRANCH.index("A")]
    print("values for R: relative MSE, sign agreement and projection scale. Full forecast also gives whole W.")
    for k,t in enumerate(TWIN_STOPS):
        A=target[:,k,R]
        mdl={name:pred[:,k,i,R] for i,name in enumerate(MODELS)}
        obs={name:diff[:,k,i,R] for i,name in enumerate(BRANCH)}
        eR=(A*A).sum(1)
        print("t",t,"R rms norm",(eR.mean())**.5,"mean W rms norm",
              np.sqrt(np.mean(np.sum(target[:,k]**2,axis=1))),"full W",*summary(pred[:,k,0],target[:,k]))
        for kind,vs in (("predict",mdl),("train",obs)):
            print(kind," ".join("%s=%.6g,%.5f,%.4g"%(name,*summary(x,A)) for name,x in vs.items()))
        if t in (16,64,128):
            print("opposite parity rescaled MSE",
                  " ".join("%s=%.6g"%(k0,ratio(scaled(seeds%2==0,q,A),A))
                           for k0,q in mdl.items() if k0 not in ("R","X")))
            print("R and X controls, forecast vs own response",
                  *(summary(mdl[name],obs[name]) for name in ("R","X")))
        if t in (64,128):
            rows=counts[:,int(t==128)]
            print("changed answers vs B, model applied to actual B for f_ predictions")
            print("arm n Bcorrect correct targetdiff diff exact newerror sameerror F1")
            for i,name in enumerate(READOUT):
                c=rows[:,i].sum(0)
                print(name,*c.astype(int),"%.6g"%(2*c[5]/max(1,c[3]+c[4])))
            if t==64:
                registration(S,d,n,age,t,A,mdl,obs,rows,results)
    return target[:,3,R]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="transfer")
    p.add_argument("--boot",type=int,default=20000)
    p.add_argument("--save",action="store_true")
    opt=p.parse_args()
    folder=TMP/opt.folder
    for stage in ("pre","post","eval"):
        seal(folder,stage+"_*.npz")
    results={}
    compact={}
    print("Generalization of A/B, d4,16 x n3,10, 1024 and 4096 plus 1,4,16,64,128. "
          "Torch init s. Training PCG64 [s,d,n,0], suffix [s,d,n,age,1]. "
          "Independent forecast and test PCG64 [s,d,n,age,2 or 3].")
    print("Uncertainty paired 2305001",opt.boot,"whole roots, percentile, pointwise only.")
    S=None
    for d,n in SHAPES:
        a,b,c=[gather(folder,stage,d,n) for stage in ("pre","post","eval")]
        seeds=a["seeds"]
        assert np.array_equal(seeds,b["seeds"]) and np.array_equal(seeds,c["seeds"])
        if S is None:
            S=Stat.__new__(Stat)
            S.B=np.random.default_rng(2305001).multinomial(
                    len(seeds),np.full(len(seeds),1/len(seeds)),size=opt.boot)/len(seeds)
            S.tests=[]
            compact["seeds"]=seeds
        assert np.array_equal(seeds,compact["seeds"])
        cut=10*np.linalg.norm(a["z"][:,:,0],axis=-1)
        bad=(np.abs(a["pred"]).max((2,4))>cut[:,:,None])|~np.isfinite(a["pred"]).all((2,4))
        print("d",d,"n",n,"seed range",seeds[[0,-1]],"fallbacks",bad.sum(),
              "nonfinite observed",np.sum(~np.isfinite(b["obs"])))
        assert not bad.any() and np.isfinite(b["obs"]).all()
        print("max RMS² mismatch, flips, gain/top edit norm, adaptive norm mismatch",
              b["check"][:,:,:4].max((0,1)),"cubic gradient residual ratio",
              b["check"][:,:,4].sum(0)/b["check"][:,:,5].sum(0))
        for j,age in enumerate(AGES):
            target=detail(S,d,n,age,seeds,b["obs"][:,j],a["pred"][:,j],c["decisions"][:,j],results)
            k=f"_{d}_{n}_{age}"
            compact["response"+k]=target
            compact["pred"+k]=a["pred"][:,j,3,0,d:d*(d+1)]
            compact["choices"+k]=c["decisions"][:,j,0]
    print("\nAcross width, length, age. Pair by the shared Torch initialization seed.")
    for n in (3,10):
        for age in AGES:
            S.mean(f"P6 sign d16−4 n{n} at {age}",results[16,n,age]["sign"]-results[4,n,age]["sign"],
                   **({"lo":.03} if (n,age)==(10,4096) else {}))
        S.show(f"P8 cubic F1 early−late n{n} d16",
               results[16,n,1024]["cubic"]-results[16,n,4096]["cubic"],lo=.10)
    for age in AGES:
        S.show(f"P8 (gain−top) n10−n3 d16 {age}",results[16,10,age]["gt"]-results[16,3,age]["gt"])
        def energy(n):
            u,v=results[16,n,age]["energy"]
            return S.stats(u)/S.stats(v)
        S.show(f"P7 R+X energy ratio n10−n3 {age}",energy(10)-energy(3))
    print("P6–P8 count",len(S.tests),"passed",sum(v for name,v in S.tests),
          "missed",[name for name,v in S.tests if not v])
    if opt.save:
        np.savez_compressed(folder/"transfer.npz",**compact)
        seal(folder,"transfer.npz")


if __name__=="__main__":
    main()
