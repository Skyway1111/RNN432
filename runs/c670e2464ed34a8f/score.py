"""Locked paired summaries. Contrasts use whole starts, including both first signs."""
import argparse
from functools import cache
import numpy as np
from scipy.stats import rankdata

from trial import (TMP,AGE,TAPS,LAWS,DIAG,SIG,geom,read_state,specs,rate,reset,
                   NODES,PROB,PAIRS)
from study import sample,load_observed,seal


def signed_width(w):
    a,p,*_,width,lam=geom(w)
    return np.where(((a>0)&(p>0)).all(-1,keepdims=True),np.clip(width,-32,32),-32)


def crossing(pair):
    diff=(pair[:,:,1]-pair[:,:,0]).mean(-1)
    return np.where(diff>0,np.arange(320,4224,64),256).max(-1)


def opposite(seeds,x,y=None):
    """Each outcome is scored using the other parity, with separate fits by law."""
    out=np.empty_like(x if y is None else y,dtype=float)
    for p in (0,1):
        test=(seeds%2)==p
        if not test.any() or test.all():
            raise ValueError("need both parities")
        if y is None:
            out[test]=np.median(x[~test])
        else:
            joint=x[~test]
            mu,sd=joint.mean(0),joint.std(0)
            design=(x-mu)/np.where(sd>1e-10,sd,1.)
            lhs=np.c_[np.ones(len(x)),design]
            X=lhs[~test]
            coef=np.linalg.solve(X.T@X+1e-3*np.eye(X.shape[1]),X.T@y[~test])
            out[test]=lhs[test]@coef
    return out


def by_start(x):
    return x.reshape(len(x),-1).mean(1)


def ratio(pred,obs):
    return np.mean((pred-obs)**2)/np.mean(obs*obs)


def cor(x,y):
    return np.corrcoef(x.ravel(),y.ravel())[0,1]


def agree(x,y):
    return .5+.5*np.sign(x)*np.sign(y)


@cache
def draw(n,b):
    return np.random.default_rng(2302000).multinomial(n,np.full(n,1/n),size=b)


class Stat:
    def __init__(self,mask,b):
        self.M=draw(len(mask),b)[:,mask]
        self.B=self.M/self.M.sum(1)[:,None]
        self.tests=[]

    def stats(self,x):
        return np.r_[np.mean(x),self.B@by_start(x)]

    def show(self,name,v,lo=-np.inf,hi=np.inf):
        lower,upper=np.quantile(v[1:],[.025,.975])
        verdict=""
        if lo!=-np.inf or hi!=np.inf:
            ok=(lo<lower) and (upper<hi)
            self.tests.append((name,ok))
            verdict=f" ({lo:.5g},{hi:.5g}) "+("PASS" if ok else "MISS")
        print(f"{name:36s} {v[0]: .8g} [{lower:.8g}, {upper:.8g}]{verdict}")

    def mean(self,name,x,**kw):
        self.show(name,self.stats(x),**kw)

    def div(self,name,x,y,**kw):
        self.show(name,self.stats(x)/self.stats(y),**kw)

    def mse(self,name,pred,truth,**kw):
        self.div(name,(pred-truth)**2,truth**2,**kw)

    def corr(self,name,pred,truth,**kw):
        x=self.stats(pred)
        y=self.stats(truth)
        cov=self.stats(pred*truth)-x*y
        self.show(name,cov/np.sqrt((self.stats(pred**2)-x*x)*(self.stats(truth**2)-y*y)),**kw)

    def median(self,name,x,**kw):
        values=x.ravel()
        idx=np.argsort(values)
        rows=idx//(len(values)//len(x))
        out=np.empty(len(self.M)+1)
        out[0]=np.median(values)
        for k in range(0,len(self.M),500):
            c=np.cumsum(self.M[k:k+500,rows],axis=1)
            h=c[:,-1:]/2
            i=(c>=h).argmax(1)
            j=(c>h).argmax(1)
            out[1+k:1+k+len(c)]=(values[idx[i]]+values[idx[j]])/2
        self.show(name,out,**kw)


def tap(t):
    return TAPS.index(t)


def scaled_signals(path,measure):
    # Transport each law onto Gaussian elapsed exposure by piecewise interpolation.
    n=len(path)
    result=np.zeros_like(path)
    for i in range(n):
        clock=measure[i,:,0]
        y=path[i,:,0]
        x=measure[i]
        k=np.clip(clock.searchsorted(x)-1,0,len(clock)-2)
        r=(x-clock[k])/(clock[k+1]-clock[k]+1e-40)
        result[i]=y[k]+r[...,None]*(y[k+1]-y[k])
    return result


def pressure_report(S,f):
    print("P1 pressure. Order N L H S Q. Ratio medians pool both signs.")
    pi,pz=f["pI"],f["pZ"]
    print("intact medians",np.median(pi,(0,2)),"reset",np.median(pz,(0,2)))
    print("negative reset fractions",(pz<0).mean((0,2)))
    print("asymptotic/finite medians (intact N L H)",np.median(f["asympt"]/pi[:,:3],(0,2)))
    S.median("N intact absolute fractional error",abs(f["asympt"][:,0]/pi[:,0]-1),hi=.025)
    S.median("L/N intact",pi[:,1]/pi[:,0],lo=3)
    S.median("S/N intact",pi[:,3]/pi[:,0],hi=.20)
    S.median("L/N reset",pz[:,1]/pz[:,0],lo=.85,hi=1.15)
    S.median("Q/N intact",pi[:,4]/pi[:,0])
    S.median("Q/N reset",pz[:,4]/pz[:,0])


def controls(seeds,z,f,width,diag,age):
    print("Free reset controls. Contrast MSE/zero pooled L H S Q vs N. Oracle uses suffix measurements.")
    obs=width[:,:,5:10]
    obsN=obs[:,:,:1]
    p=signed_width(f["model"][:,:,5:10])
    untreated=signed_width(f["uncorrected"][:,:,5:10])
    d=diag[:,:,5:10]
    metrics={k:d[...,DIAG.index(k)] for k in DIAG}
    predictions={"model":p,"no_noise_drift":untreated,"fixed_rail":f["rail"],
                 "linear":f["linear"],"gauss_cube":np.repeat(f["cube"][:,:,None],5,axis=2)}
    for key in ("ce","g","g2","step","step2"):
        predictions["oracle_"+key+"_time"]=scaled_signals(obs,metrics[key])
    for key in ("init_ce","init_g","init_u"):
        r=metrics[key][:,1]/metrics[key][:,1,:1]
        predictions["oracle_"+key]=obsN*r[:,None,:,None]
    ab=geom(z[:,0])[2]
    start=np.c_[np.log(ab),np.log(f["metric"]),f["g0"][:,0],np.log(f["pI"][:,0])]
    print("controls ",*predictions,"parity_mean parity_cube parity_rail parity_weight parity_combined")
    for t in (64,256,1024,2048,4096):
        j=tap(t)
        y=obs[:,j]
        truth=y[:,1:]-y[:,:1]
        val=[ratio(v[:,j,1:]-v[:,j,:1],truth) for v in predictions.values()]
        mean=opposite(seeds,np.zeros((len(y),1)),truth.reshape(len(y),-1)).reshape(truth.shape)
        def scale(model):
            out=np.zeros_like(y)
            for parity in (0,1):
                test=seeds%2==parity
                out[test]=model[test]*((model[~test]*y[~test]).sum((0,2))/(model[~test]**2).sum((0,2)))[None,:,None]
            return out[:,1:]-out[:,:1]
        power=scale(predictions["gauss_cube"][:,j])
        rail=scale(f["rail"][:,j])
        pred=opposite(seeds,start,truth.reshape(len(y),-1)).reshape(truth.shape)
        stack=[]
        for q in range(1,5):
            oracles=np.column_stack([np.log(metrics[k][:,j,q]/metrics[k][:,j,0])
                                     for k in ("init_ce","init_g","init_u","ce","g","step","g2","step2")])
            features=np.c_[start,oracles,y[:,0],f["g0"][:,q],np.log(f["pI"][:,q]+1e-250),
                           f["rail"][:,j,q]-f["rail"][:,j,0]]
            stack.append(opposite(seeds,features,truth[:,q-1]))
        val+=[ratio(q,truth) for q in [mean,power,rail,pred,np.stack(stack,1)]]
        print("t",t," ".join("%.6g"%x for x in val))


def summary(S,f,raw,width,w,diag,age,keys):
    fore=signed_width(f["model"])
    arm=list(f["arms"])
    early=age==2048
    print("Observed mean signed widths. N Gaussian L chi1 H chi4 S shell Q quadrature A,B paired.")
    print("I original, Z same-decision reset, C center and metric constrained. Taps",*TAPS)
    for k,name in enumerate(keys):
        line=" ".join(f"{v:.6f}" for v in width[:,:,k].mean((0,2)))
        print(f"{name:8s} {line}")
        if name in arm:
            price=fore[:,:,arm.index(name)].mean((0,2))
            print(f"{'pred':8s}"," ".join(f"{v:.6f}" for v in price))
    print("Native CE per step, mean batch |gradient|, RMS |gradient|, mean Adam data-step norm, "
          "tangent squared energy fraction, ordinary mean error, ties at endpoint, orientation failures at endpoint, counts negative-width steps, invalid steps, total edit, total v-side edit.")
    a,p,ab,l,h,c,gw,lam=geom(w)
    for i,key in enumerate(keys):
        d=diag[:,-1,i].mean(0)
        tie=(np.maximum(0,np.arctan(l[:,-1,i])-np.arctan(h[:,-1,i]))/(2*np.pi)).sum(1).mean()
        bad=(np.minimum(a[:,-1,i],p[:,-1,i])<=0).any(1).sum()
        print(f"{key:8s}"," ".join("%.7g"%x for x in
               (d[0]/4096,d[1]/4096,np.sqrt(d[6]/4096),d[2]/4096,d[5]/d[6],d[8]/4096,
                tie,bad,diag[:,-1,i,13].sum(),diag[:,-1,i,15].sum(),d[12],d[18])))
    print("Baseline N and all intervention errors for width, recurrent block, 10 weights and signs.")
    ix=[keys.index(k) for k in arm]
    for j in [tap(256),tap(1024),tap(4096)]:
        wp=w[:,j,ix]
        ww=w[:,0,ix]
        err=f["model"][:,j]-wp
        init=width[:,0,ix]
        obs=width[:,j,ix]
        print("t",TAPS[j],"arm Width relMSE R relMSE all relMSE R sign, ΔR00 R01 R10 R11, predictions")
        for k,name in enumerate(arm):
            actual=(wp-ww)[:,k]
            pred=actual+err[:,k]
            chg=obs[:,k]-init[:,k]
            print(f"{name:7s}"," ".join("%.7g"%x for x in
                (ratio(fore[:,j,k]-init[:,k],chg),ratio(pred[:,2:6],actual[:,2:6]),ratio(pred,actual),
                 agree(pred[:,2:6],actual[:,2:6]).mean(),*actual[:,2:6].mean(0),*pred[:,2:6].mean(0))))
    print("Signed intervention contrasts relative to Gaussian, combined and individual laws.")
    for k in (0,5):
        for j in (tap(256),tap(1024),tap(4096)):
            F=f["model"][:,j,k:k+5]; O=w[:,j,k:k+5]
            T=O[:,1:]-O[:,:1]; P=F[:,1:]-F[:,:1]
            projs=fore[:,j,k+1:k+5]-fore[:,j,k:k+1]
            truth=width[:,j,k+1:k+5]-width[:,j,k:k+1]
            print(keys[k][0],TAPS[j],"contrast R MSE",ratio(P[:,:,2:6],T[:,:,2:6]),
                  "R sign",agree(P[:,:,2:6],T[:,:,2:6]).mean(),"W MSE",ratio(P,T))
            for a1,law in enumerate("LHSQ"):
                print(law,"width contrast mean, pred, relMSE, r, sign",truth[:,a1].mean(),projs[:,a1].mean(),
                      ratio(projs[:,a1],truth[:,a1]),cor(projs[:,a1],truth[:,a1]),agree(projs[:,a1],truth[:,a1]).mean())
            if (k==5 and (not early and j in (4,6) or early and j==6)) or (not early and k==0 and j==6):
                hi=.45 if early else .20 if k==5 else .40
                S.mse(f"P2 {keys[k][0]} pooled width MSE {TAPS[j]}",projs,truth,hi=hi)
                if k==5 and not early:
                    S.corr(f"P2 {keys[k][0]} width r {TAPS[j]}",projs,truth,lo=.80)
                S.mse(f"{keys[k][0]} pooled R MSE {TAPS[j]}",P[:,:,2:6],T[:,:,2:6])
                S.mean(f"{keys[k][0]} pooled R signs {TAPS[j]}",agree(P[:,:,2:6],T[:,:,2:6]))
    if not early:
        pressure_report(S,f)
        j=tap(1024)
        obs=width[:,j,10:15]
        P=f["rail"][:,j]
        S.mse("P1 constrained width MSE",P,obs,hi=.035)
        S.mse("P1 constrained L-S MSE",P[:,1]-P[:,3],obs[:,1]-obs[:,3],hi=.10)
        S.mean("P1 constrained L-S",obs[:,1]-obs[:,3],lo=.20)
        S.mean("P1 constrained L-N",obs[:,1]-obs[:,0],lo=0)
        S.mean("P1 constrained N-S",obs[:,0]-obs[:,3],lo=0)
        S.mean("P2 free reset L-N",width[:,j,6]-width[:,j,5],lo=.10)
        S.mean("P2 free reset N-S",width[:,j,5]-width[:,j,8],lo=.07)
        S.mean("P2 free intact L-S late",width[:,-1,1]-width[:,-1,3],lo=.10)
        S.mse("P2 pure cube N +256",f["cube"][:,3],width[:,3,5],hi=.06)
    else:
        S.mean("P2 free reset L-S late",width[:,-1,6]-width[:,-1,8],lo=0)
    print("Constrained N,L,H,S,Q. MSE finite, universal N cube, power ν+1 (N,L,H), linear. Free N MSE pure/sat.")
    for j in range(1,7):
        C=width[:,j,10:15]
        print("at",TAPS[j],"finite",((f["rail"][:,j]-C)**2).mean((0,2))/(C**2).mean((0,2)),
              "cube",ratio(f["pure"][:,j,:1],C),"law",ratio(f["pure"][:,j],C[:,:3]),
              "linear",ratio(f["linear"][:,j],C),"free",
              ratio(f["cube"][:,j],width[:,j,5]),ratio(f["sat"][:,j],width[:,j,5]))
    tau=np.cumsum(rate(age+np.arange(TAPS[-1])))
    for j1,j2 in ((3,4),(4,6)):
        exponent=np.log(width[:,j2,10:15]/width[:,j1,10:15])/np.log(tau[TAPS[j2]-1]/tau[TAPS[j1]-1])
        print("effective C log-width exponent wrt rate",TAPS[j1],TAPS[j2],
              "median",np.median(exponent,(0,2)))
        for i,k in enumerate(LAWS): S.mean("C exponent "+k+" "+str(TAPS[j1]),exponent[:,i])
    print("End-of-run clipping events",int((abs(gw)>32).sum()),"projection fallbacks",f["summary"][:,-1,:,-2].sum(0))
    return fore


def transfer(S,seeds,width,diag,f,fore,track,age,keys):
    def get(k,t):
        return width[:,tap(t),keys.index(k)]
    def moved(a,b,key,t):
        x=get("Z"+a,t)
        y=get("Z"+b,t)
        u=get(key+a,t)
        v=get(key+b,t)
        return (v-y)+(x-u),2*(x-y)
    def test(a,b,key,t,**kw):
        S.div("transfer "+a+b+" "+key+" +"+str(t),*moved(a,b,key,t),**kw)
    def two(a,b,key,t):
        return get(key+a,t)-get(key+b,t)
    print("Transfer fractions are ratios of means, averaged over reciprocal directions.")
    for a,b in ("LS","QN","AB"):
        for name in ("m","v","mv","sham","same","gnorm","step","fixv","fixed","plus","minus","alt"):
            if name+a in keys:
                print(a+b,name,"at +16..+4096"," ".join("%.7g"%(x.mean()/y.mean()) for x,y in
                    (moved(a,b,name,t) for t in TAPS[1:])))
    if age==8192:
        print("P3")
        for key,lo,hi in (("m",.55,np.inf),("v",-.15,.15),("sham",-.30,.30),("same",.75,np.inf),
                          ("gnorm",-.25,.25),("step",-.18,.18),("plus",-.15,.15),("minus",-.15,.15),("alt",-.15,.15)):
            test("L","S",key,1024,lo=lo,hi=hi)
        test("L","S","sham",4096,lo=.40)
        test("L","S","alt",4096,lo=-.08,hi=.08)
        def diff(W,labels):
            return np.stack([W[:,4,labels.index(k)]-W[:,4,labels.index("Z"+k[-1])]
                             for k in ["mL","mS","shamL","shamS"]],1)
        S.mse("P3 m and live sham contrasts",diff(fore,list(f["arms"])),diff(width,keys),hi=.10)
        print("Control edit and dose. Centers are unaltered by T at fixed a,p.")
        for a in "LS":
            i=keys.index("m"+a)
            for name in ("sham","plus","minus","alt"):
                j=keys.index(name+a)
                delta=abs(diag[:,:,j,12]-diag[:,:,i,12]).max()
                print(name+a,"max abs cumulative edit difference",delta,"final mean edit ratio",
                      diag[:,-1,j,12].mean()/diag[:,-1,i,12].mean(),
                      "final signed width by column",width[:,-1,j].mean(0))
        print("max abs norm clamp mismatch",diag[:,:,:,14].max())
    print("P4")
    mid=1024 if age==2048 else 256
    S.mean("P4 reset Q-N early",two("Q","N","Z",mid),lo=.05 if age==2048 else .01)
    S.mean("P4 reset Q-N late",two("Q","N","Z",4096),hi=-.015 if age==2048 else -.05)
    measured=crossing(track)
    pred=crossing(f["cross"])
    med=opposite(seeds,measured)
    print("Crossing grid. first permanent Q≤N, +256..4096, terminal censor 4160")
    print("counts <=256 and >4096",np.sum(measured==256),np.sum(measured==4160),
          "predicted",np.sum(pred==256),np.sum(pred==4160))
    print("median and 10/90 percentiles",np.quantile(measured,[.5,.1,.9]),np.quantile(pred,[.5,.1,.9]))
    S.mean("Q-N crossing",measured)
    S.mean("Q-N crossing forecast",pred)
    S.corr("Q-N crossing correlation",pred,measured)
    S.mean("Q-N timing MAE",abs(pred-measured))
    S.mean("Q-N median timing MAE",abs(med-measured))
    S.div("P4 timing MAE / median",abs(pred-measured),abs(med-measured),hi=.8)
    if age==8192:
        for t in (256,4096):
            test("Q","N","m",t,lo=.65)
            test("Q","N","v",t,lo=-.1,hi=.1)
    print("P5. Paired radii per ray and matched label gradient.")
    direction={"hi":-.01} if age==2048 else {"lo":.10}
    S.mean("P5 reset A-B +64",two("A","B","Z",64),**direction)
    S.mean("P5 reset A-B +1024",two("A","B","Z",1024),lo=.50)
    test("A","B","m",1024,lo=.75)
    for t in (64,256,1024,4096):
        d=two("A","B","Z",t)
        r=fore[:,tap(t),-4]-fore[:,tap(t),-3]
        print("paired reset A-B",t,"predicted, observed, MSE/zero",r.mean(),d.mean(),ratio(r,d))
    return pred,measured


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="held")
    p.add_argument("--boot",type=int,default=20000)
    p.add_argument("--save",action="store_true")
    opt=p.parse_args()
    folder=TMP/opt.folder
    np.set_printoptions(precision=7,linewidth=180,suppress=False)
    print("Frozen FP64 M2,2. B=1024. Torch CPU init and NumPy PCG64 [s,0], continuations [s,1+j] / [s,3+j].")
    print("Bootstrap PCG64 2302000",opt.boot,"whole-start draws. Pointwise percentile, no multiplicity correction.")
    print("Q nodes/weights",NODES,PROB,"A,B normalized lo hi p_lo",PAIRS)
    for pat in ("pre*.npz","forecast*.npz","post*.npz"): seal(folder,pat)
    results=[]
    compact={}
    for age in AGE:
        seeds,z=sample(folder,age)
        with np.load(folder/f"pre{age}.npz") as file:
            mask=file["eligible"]
            print("\nAge",age,"all seeds",file["seeds"][[0,-1]],"eligible",len(seeds),"of",len(mask))
            raww=file["raw"][:,0]
            print("opposite input signs",int((raww[:,0]*raww[:,1]<0).sum()),
                  "excluded before treatment",len(mask)-len(seeds))
            print("eligible seed offsets",*(seeds-file["seeds"][0]))
        S=Stat(mask,opt.boot)
        f=dict(np.load(folder/f"forecast{age}.npz"))
        assert np.array_equal(seeds,f["seeds"])
        keys=list(specs(age))
        raw,meta=load_observed(folder,age)
        w=read_state(raw)[...,0,:]
        diag=raw[...,30:]
        track=np.concatenate([np.load(q)["track"] for q in sorted(folder.glob(f"post{age}_*.npz"))])
        print("Minimum positive multiplier",meta[:,0].min(),"max second moment, Q mean, flips, roundoff, determinant",meta[:,1:].max(0))
        print("Nonfinite values",np.size(raw)-np.isfinite(raw).sum())
        wid=signed_width(w)
        assert np.max(abs(track[:,[0,12,28,60]]-wid[:,3:,[5,9]]))<1e-10
        before=geom(w[:,0,0])[5]
        now=geom(w[:,0,5])[5]
        print("max center change after reset",abs(now-before).max(),"angular disagreement bound",
              (abs(np.arctan(now)-np.arctan(before))/(2*np.pi)).sum(1).max())
        fore=summary(S,f,raw,wid,w,diag,age,keys)
        pred,observed=transfer(S,seeds,wid,diag,f,fore,track,age,keys)
        controls(seeds,z,f,wid,diag,age)
        compact.update({f"{name}{age}":v for name,v in dict(seeds=seeds,keys=keys,z=z,
                        width=wid,fore=fore,arms=f["arms"],pI=f["pI"],pZ=f["pZ"],
                        cross=np.stack([pred,observed]),cube=f["cube"],rail=f["rail"],
                        actualR=w[:,[4,6],:10,2:6],forecastR=f["model"][:,[4,6],:10,2:6]).items()})
        print("Checks",age,len(S.tests),"passed",sum(ok for _,ok in S.tests))
        results.extend((age,name,ok) for name,ok in S.tests)
    print("\nPooled count",len(results),"passed",sum(ok for _,_,ok in results),
          "misses",[(age,name) for age,name,ok in results if not ok])
    if opt.save:
        np.savez_compressed(folder/"paired.npz",**compact)
        seal(folder,"paired.npz")


if __name__=="__main__":
    main()
