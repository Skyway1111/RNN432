"""Whole-seed paired intervals. Secondary cross-fits train on opposite seed parity."""
import numpy as np
from scipy.optimize import isotonic_regression, minimize_scalar
from scipy.special import expit

from az import centers as c, overlap as o, tiny
from experiments.tiny_sectors import measure
from records import load, stats, xy
from natural import CHECK, MODELS


def fmt(x):
    return " ".join("%.7g" % float(v) for v in np.ravel(x))


def corr(x,y):
    u,v = np.ravel(x), np.ravel(y)
    if not (np.std(u) and np.std(v)):
        return np.nan
    return np.corrcoef(u,v)[0,1]


class Boot:
    def __init__(self,n,key):
        self.n=n
        self.w=np.random.default_rng(key).multinomial(n,np.full(n,1/n),20000).astype(float)/n

    def ci(self,x):
        return np.quantile(x,[.025,.975])

    def report(self,name,x,d=None,lt=None,gt=None):
        x=np.asarray(x,float).reshape(self.n,-1).mean(1)
        point=x.mean()
        vals=self.w@x
        if d is not None:
            d=np.asarray(d,float).reshape(self.n,-1).mean(1)
            vals=vals/(self.w@d)
            point=point/d.mean()
        self.show(name,point,vals,lt,gt)

    def show(self,name,point,vals,lt=None,gt=None):
        lo,hi=self.ci(vals)
        suffix=""
        if lt is not None or gt is not None:
            yes=(lt is None or hi<lt) and (gt is None or lo>gt)
            suffix=(" PASS" if yes else " MISS")+(" <"+str(lt) if lt is not None else "")+(" >"+str(gt) if gt is not None else "")
        print(name,fmt(point),"["+fmt([lo,hi])+"]"+suffix)


def first(times,w):
    hit=o.oriented(w)&(abs(stats(w)[1]-.5)>=.20)
    return np.where(hit,times,81920).min(-1)


def fscore(w):
    return np.where(o.oriented(w),stats(w)[1],.5)


def strict(w):
    m=np.array([measure(tiny.unpack(t))[0] for t in w])
    return (m[:,0]>0).astype(int)+2*(m[:,2]>0).astype(int),m[:,1]


def controls(seed,theta,m,v,y):
    A,B,l,h=c.coord(theta)
    z=np.log(A/B)
    p={}
    for name in ["isotonic","expit(kz)","ridge","ridge+odd"]:
        p[name]=np.empty(len(y))
    for mask in (seed%2==0,seed%2==1):
        train=~mask
        idx=np.flatnonzero(train)
        idx=idx[np.argsort(abs(z[idx]))]
        val=(y[idx]-.5)*np.sign(z[idx])
        g=isotonic_regression(val).x.clip(min=0.)
        p["isotonic"][mask]=.5+np.sign(z[mask])*np.interp(abs(z[mask]),np.r_[0,abs(z[idx])],np.r_[0,g])
        q=minimize_scalar(lambda k:np.mean((expit(k*z[train])-y[train])**2),bounds=(0.,20.),method="bounded")
        p["expit(kz)"][mask]=expit(q.x*z[mask])
        x=np.c_[theta,np.log(np.c_[A,B,l,v].clip(1.e-15)),m/(np.sqrt(v)+1e-8),h]
        for name,t in [("ridge",x),("ridge+odd",np.c_[x,z,z*abs(z),z**3,np.tanh(z),np.tanh(2*z)])]:
            a=((t-t[train].mean(0))/t[train].std(0).clip(1e-8)).clip(-12,12)
            X=a[train]
            avg=y[train].mean()
            coef=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@(y[train]-avg))
            p[name][mask]=(avg+a[mask]@coef).clip(0.,1.)
    return p


def natural():
    b,p,l,d=map(load,["birth","prefix","locks","ordinary"])
    seed=b["seed"]
    for a in (d,p,l):
        np.testing.assert_array_equal(a["seed"],seed)
    u=p["state"]
    w=u[:,:,0]
    t=d["state"][:,-1,0]
    ok=o.oriented(t)
    f=fscore(t)
    m=l["law8192_enroll"]
    print("P1 natural, counts roots, eligible8192, final oriented, losses after enrolment and later entries",
          len(t),m.sum(),ok.sum(),(m&~ok).sum(),(~m&ok).sum(),"total steps unoriented among enrolled",d["info"][m,6].sum())
    print("W0 signed split at 65536, final positive >50%, mean, sd, percentiles",fmt([(f[ok]>.5).sum(),f[ok].mean(),f[ok].std()]),fmt(np.percentile(f[ok],[0,5,25,50,75,95,100])))
    z=b["law"][:,-1]
    pred=fscore(z)
    j,k=strict(t)
    jhat,khat=strict(z)
    dom=(pred-.5)*(f-.5)>0
    joint=(j==jhat)&(o.oriented(z)==ok)&(~ok|dom)
    print("true/pred support count none/first/second/both",np.bincount(j,minlength=4),np.bincount(jhat,minlength=4),
          "positive tie mass",sum(k>0),"true mean tie mass",fmt(k.mean()))
    print("correct support, dominant, joint",sum(j==jhat),dom[ok].sum(),joint.sum(),
          "missed joint seeds",*seed[~joint])
    bad=ok&~b["law_ok"]
    rr=((t[:,2:6]-z[:,2:6])**2).sum(1)
    print("birth fallback diagnostics among eventual opposing. fraction of R SSE",fmt(rr[bad].sum()/rr[ok].sum()))
    print("seed, first observed eligible cut, f, predicted f, squared R error, predicted oriented")
    for i in np.flatnonzero(bad):
        Z=np.concatenate([w[i],d["state"][i,:,0]])
        times=np.r_[p["cuts"],d["stops"]]
        first_cut=min(times[np.array([o.eligible(W) for W in Z])],default=81920)
        print(seed[i],first_cut,fmt([f[i],pred[i],rr[i]]),o.oriented(z[i]))
    a=Boot(len(seed),2395000)
    a.report("P1 birth joint accuracy",joint,gt=.90)
    a.report("birth support only",j==jhat)
    t0=list(p["cuts"]).index(4096)
    times=np.r_[p["cuts"][t0:],d["stops"]]
    path=np.concatenate([w[:,t0:],d["state"][:,:,0]],1)
    assert np.array_equal(times[1:],b["stops"])
    guess=np.concatenate([b["prefix"][:,[-1],0],b["law"]],1)
    act,est=first(times,path),first(times,guess)
    print("first 70% tap including censor",*times,81920)
    print("observed",*[sum(act==k) for k in [*times,81920]],"predicted",*[sum(est==k) for k in [*times,81920]])
    a.report("P1 birth 70% tap MAE incl censored",abs(act-est),lt=6500)
    a.report("birth 70% tap exact incl censored",act==est)
    a.report("70% tap median MAE control",abs(act-np.median(act)))
    a=Boot(ok.sum(),2395000)
    a.report("P1 birth dominance",dom[ok],gt=.72)
    a.report("P1 birth f MAE",abs(pred[ok]-f[ok]),lt=.04)
    a.report("P1 birth R MSE relative W0",(t[ok,2:6]-z[ok,2:6])**2,(t[ok,2:6]-w[ok,0,2:6])**2,lt=.15)
    print("conditional on oriented endpoint, valid law, f MAE, MSE, correlation, dominance count, R RMSE")
    for name in [*MODELS,"teacher","sector","radial",*[f"law{i}" for i in CHECK]]:
        g=b if name in b else l
        W=g[name] if g[name].ndim==2 else g[name][:,-1]
        y=fscore(W)[ok]
        lab=(f[ok]-.5)*(y-.5)>0
        print(name, g.get(name+"_ok",o.oriented(W)).sum(),
              fmt([abs(y-f[ok]).mean(),np.mean((y-f[ok])**2),corr(y,f[ok]),lab.sum(),np.sqrt(np.mean((t[ok,2:6]-W[ok,2:6])**2))]))
    i0=np.sign(t[ok,0])*(f[ok]-.5)
    print("Early raw physical winner hits on all eventual oriented. age, opposing, eligible, |a|, |d|, |a*d|, v product, q, truth-signed f hits, mean |f-.5| when oriented")
    for age,h in zip(p["cuts"],u[ok].transpose(1,0,2,3)):
        W=h[:,0]
        A=W[:,:2]
        P=W[:,6:8]-W[:,8:]
        V=-np.log(h[:,2,:2].clip(1e-300))-np.log(h[:,2,6:8].clip(1e-300))
        n=o.oriented(W)
        raw=[abs(A),abs(P),abs(A*P),V,abs(A+P/2)]
        hits=[np.sum((r[:,0]-r[:,1])*i0>0) for r in raw]
        print(age,n.sum(),sum(o.eligible(x) for x in W),*hits,
              sum((fscore(W)-.5)*(f[ok]-.5)>0),fmt(abs(fscore(W)[n]-.5).mean()) if n.any() else "-")
    print("equality of scaled RMS gradients. age n; x,y sd and corr; log residual RMSE for U input / U readout / R rows / R cols; vs equal denominator")
    for age,h in zip(np.r_[p["cuts"],d["stops"]],np.concatenate([u,d["state"]],1).transpose(1,0,2,3)):
        if age<1536:
            continue
        h=h[o.oriented(h[:,0])]
        a0,_,v=c.pack(h,age)
        x,y=xy(h[:,0])
        D=-.5*np.log(v.clip(1e-300))
        gaps=np.c_[D[:,0]-D[:,1],D[:,2]-D[:,3],D[:,4:6]-D[:,6:8],D[:,[4,6]]-D[:,[5,7]]]
        ans=np.c_[x,y,-y,-y,-x,-x]
        def rms(g):
            return np.sqrt(np.array([np.mean(g[:,ix]**2) for ix in [[0],[1],[2,3],[4,5]]]))
        print(age,len(h),fmt([x.std(),y.std(),corr(x,y)]),fmt(rms(gaps-ans)),fmt(rms(gaps)))
    a=Boot(m.sum(),2395000)
    y=f[m]
    ff=fscore(l["law8192"][:,-1])[m]
    base=fscore(w[m,-1])
    err=(ff-y)**2
    a.report("P1 8192 f MSE / persistence",err,(y-base)**2,lt=.45)
    a.report("P1 8192 dominance",(y-.5)*(ff-.5)>0,gt=.85)
    a.report("8192 absolute error",abs(ff-y))
    th,mm,v=c.pack(u[m,-1],8192)
    rivals={key:fscore(l[key+"8192"][:,-1])[m] for key in MODELS[1:]}
    rivals.update(controls(seed[m],th,mm,v,y))
    print("8192 eligible. model, f MAE, MSE, sign count, r, then paired ratios")
    for k,g in dict(law=ff,persist=base,**rivals).items():
        print(k,fmt([np.mean(abs(g-y)),np.mean((g-y)**2),np.sum((g-.5)*(y-.5)>0),corr(g,y)]))
        if k in rivals:
            a.report("P1 8192 f MSE / "+k,err,(g-y)**2,lt=.5 if k in MODELS[2:] else None)
    print("forecast fallback count in opposing, enrolled rows at 8192")
    for k in MODELS:
        print(k,(ok&~b[k+"_ok"]).sum(),(m&~l[k+"8192_ok"]).sum())


if __name__=="__main__":
    natural()
