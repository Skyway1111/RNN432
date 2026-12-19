"""Pointwise inference by independent initialization, never by branch or example."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit,roots_legendre

from collect import ARMS,CORE,HERE,CUT,PROBES,PREDICTORS,digest

BOOT=1643000
DRAWS=10000
RESULT=[]
RATE=.04/np.sqrt(2)*(CUT/16384)*.01**(2*CUT/2**20)


@lru_cache(maxsize=1)
def weights(n):
    rng=np.random.default_rng(BOOT)
    return rng.multinomial(n,np.full(n,1./n),size=DRAWS)/n


def table(title,rows,mask=slice(None),goals=None):
    print("\n"+title)
    x=np.column_stack(list(rows.values()))[mask].astype(float)
    assert np.isfinite(x).all() and len(x)>0
    mean=x.mean(0)
    draws=weights(len(x)) @ x
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    print("N",len(x),"mean [paired 95%] thresholds are point criteria unless lower bound also shown")
    for i,name in enumerate(rows):
        desc=""
        if goals and name in goals:
            goal=goals[name]
            op,cut=goal[:2]
            ok={">":mean[i]>cut,"<":mean[i]<cut,"abs<":abs(mean[i])<cut}[op]
            desc=f" {op}{cut:g}"
            if len(goal)>2:
                ok=ok and lo[i]>goal[2]
                desc+=f" lower>{goal[2]:g}"
            desc+=" pass" if ok else " MISS"
            RESULT.append((name,ok))
        print(f"{name:43} {mean[i]: .7f} [{lo[i]: .7f},{hi[i]: .7f}]{desc}")
    return mean,draws


def scalar(c,n=80):
    """H(C). Rescale the integral near zero as confidence increases."""
    x,w=roots_legendre(n)
    q=np.abs(c)[...,None]
    b=np.minimum(12.,42./np.maximum(q,1.))
    y=(x+1)*b/2
    raw=np.sum(w*y*np.exp(-y*y/2)*expit(-q*y),axis=-1)*b[...,0]/(4*np.sqrt(2*np.pi))
    return np.where(c>=0,raw,1/(2*np.sqrt(2*np.pi))-raw)


def role(x,ix):
    return x[np.arange(len(x)),...,ix]


def strength(w,p,k):
    j=1-k
    p=p.reshape((-1,)+(1,)*(w.ndim-2))
    signed=p[...,None]*w[...,:2]
    readout=p[...,None]*(w[...,8:]-w[...,6:8])
    a,b,d,e=role(signed,j),role(signed,k),role(readout,j),role(readout,k)
    c=-a*d-b*e
    h=scalar(c)*((a*b)>=0)
    return dict(A=a,B=b,D=d,E=e,C=c,H=h,F=-d*h)


def summary(z,p):
    names=z["names"].tolist()
    y=z["y"]
    base=y[:,0]
    hit=(y==p[:,None]).astype(float)
    stats=z.get("stats")
    print("\narm count-hit both opposite dead changed-from-first mean-tie mean-accuracy"+(
        " mean-length mean-first512 peak-step" if stats is not None and names==ARMS else ""))
    for i,name in enumerate(names):
        counts=[int(hit[:,i].sum()),(y[:,i]==0).sum(),(y[:,i]==-p).sum(),(y[:,i]==2).sum()]
        assert sum(counts)==len(y)
        values=[z["tie"][:,i].mean(),z["acc"][:,i].mean()]
        if stats is not None and names==ARMS:
            values.extend([stats[:,i,0].mean(),stats[:,i,1].mean(),stats[:,i,2].max()])
        print(f"{name:14}",*counts,(base!=y[:,i]).sum(),*(f"{v:.7g}" for v in values))
    return dict(zip(names,hit.T))


def baseline(z,main,y):
    take=ARMS.index
    pairs=[("O","R"),("O","C"),("B","C"),("Odir","Olen"),("Odir","C"),("Olen","C"),
           ("C","N"),("M","N"),("Fresh","B"),("Oj","Ok"),("Oj","C"),("Ok","C")]
    table("H1 moment reset with fixed weights", {a+"-"+b:y[a]-y[b] for a,b in pairs},goals={
        "O-R":(">",.05,0),"O-C":(">",.07,0),"B-C":(">",.10),"Odir-Olen":(">",.04,0)})
    rows={}
    for a,b in (("Tj","Tk"),("Tj","N"),("N","Tk"),("TJ","TK"),("Ta","Tb"),("Mj","Mk"),
                ("Dj","Dk"),("Lj","Lk"),("Sj","Sk"),("Gj","Gk"),("Ej","Ek"),("Pj","N"),
                ("Pdj","N"),("Pmj","N"),("Pk","N"),("Pj","Pk"),("Pj","Pmj"),("Pj","Pdj"),
                ("j64","k64"),("j512","k512")):
        rows[a+"-"+b]=y[a]-y[b]
    for x in ("TJ-TK","Mj-Mk","Lj-Lk","Ta-Tb"):
        for sign in ("+","-"):
            rows["Tj-Tk"+sign+"("+x+")"]=rows["Tj-Tk"]+rows[x]*(1 if sign=="+" else -1)
    rows["Dj-Dk-(Lj-Lk)"]=rows["Dj-Dk"]-rows["Lj-Lk"]
    rows["Ej-Ek-(Tj-Tk)"]=rows["Ej-Ek"]-rows["Tj-Tk"]
    rows["j512-k512-(j64-k64)"]=rows["j512-k512"]-rows["j64-k64"]
    goals={name:(">",.10) for name in rows if name.startswith(("Tj-Tk+","Tj-Tk-"))}
    goals.update({"Tj-Tk":(">",.30,.20),"Tj-N":(">",.12,0),"N-Tk":(">",.08,0),
                  "Dj-Dk":(">",.20,0),"Dj-Dk-(Lj-Lk)":(">",.10,0),"Sj-Sk":(">",.15),
                  "Gj-Gk":(">",.15),"Ej-Ek-(Tj-Tk)":("abs<",.05),
                  "Pj-N":("<",0),"Pdj-N":("<",0),"j512-k512":(">",.15),
                  "j512-k512-(j64-k64)":(">",0)})
    table("H2a one-target v changes. +/- tests jointly compare each absolute mean.",rows,goals=goals)
    rows={}
    for a,b in (("Tj","Tk"),("Tj","N"),("Tk","N"),("O","R"),("Dj","Dk"),("Gj","Gk")):
        for metric in ("tie","acc"):
            v=main[metric]
            rows[a+"-"+b+" "+metric]=v[:,take(a)]-v[:,take(b)]
    table("Exact Gaussian angular mass and accuracy with first-index ties",rows)
    print("\nTj vs Tk under both forecast directions and at the fork")
    j,k=take("Tj"),take("Tk")
    tags=[("U",z["arm"]==0),("D",z["arm"]==1),("+",z["p"]>0),("-",z["p"]<0),
          ("S",z["S"]),("other",~z["S"]),("T",z["T"]),("S outside T",z["S"]&~z["T"])]
    for name,m in tags:
        print(name,m.sum(),"Tj,Tk,N hit",*[int(y[x][m].sum()) for x in ("Tj","Tk","N")],
              "Tj,Tk bilateral",
              np.sum(main["y"][m][:,[j,k]]==0,axis=0))
    print("Y gains vs losses, all changed supports, per-arm counts")
    for a,b in [("O","R"),("O","C"),("Tj","Tk"),("Tj","N"),("Tk","N"),("TJ","TK"),
                ("Mj","Mk"),("Ta","Tb"),("Dj","Dk"),("Lj","Lk"),("Gj","Gk"),("Sj","Sk")]:
        print(a,b,(y[a]>y[b]).sum(),(y[b]>y[a]).sum(),
              (main["y"][:,take(a)]!=main["y"][:,take(b)]).sum())
    stats=main["stats"]
    print("max local norm error",stats[:,:,4].max(),"sum vs target max",
          abs(stats[:,:,0]-stats[:,:,3])[stats[:,:,3]>0].max())
    globalnorm=stats[:,[take(a) for a in ("GN","Gj","Gk")],0]
    print("external path common length",globalnorm.min(),globalnorm.max(),"range",np.ptp(globalnorm))
    print("first-step max length disagreement for local equalities")
    for a,b in (("Dj","N"),("Dk","N"),("Lj","Tj"),("Lk","Tk"),("Odir","C"),
                ("Olen","O"),("Pdj","N"),("Gj","Gk")):
        print(a,b,np.max(abs(stats[:,take(a),5]-stats[:,take(b),5])))


def quantile(label,x):
    print(label,".05 .25 .5 .75 .95",*np.round(np.quantile(x,[.05,.25,.50,.75,.95]),7))


def predict(z,main):
    p=z["p"]
    t=z["T"]
    true=main["y"][:,[ARMS.index(m) for m in ("Tj","Tk")]]
    hits=np.all(z["prior"]==true[:,None],axis=2)
    exact=((true[:,0]==p)&(true[:,1]==0)).astype(float)
    alt=(true[:,0]==0)&(true[:,1]==p)
    other=(true[:,0]!=true[:,1])&(exact==0)&~alt
    print("\nActual Tj=p,Tk=both, reverse, other change",int(exact.sum()),alt.sum(),other.sum())
    base=hits[:,0].astype(float)
    rows={"ordered "+n:hits[:,i] for i,n in enumerate(PREDICTORS)}
    rows.update({"A over "+name:base-hits[:,i] for i,name in enumerate(PREDICTORS) if i})
    rows["repeat actual N"]=(main["y"][:,0,None]==true).all(1)
    table("H2b frozen predictions on all starts, both labels including side",rows,goals={
        "ordered small input":(">",.78),"A over prior one":(">",.12),"A over uniform switch":(">",.12)})
    print("selector, n, true exact, reverse, precision, recall, outside precision")
    for i,name in enumerate(PREDICTORS):
        flag=z["prior"][:,i,0]!=z["prior"][:,i,1]
        if flag.any() and not flag.all():
            print(name,flag.sum(),int(exact[flag].sum()),alt[flag].sum(),
                  *np.round([exact[flag].mean(),exact[flag].sum()/exact.sum(),exact[~flag].mean()],6))
    table("Input threshold",{"switch on T":exact},t,{"switch on T":(">",.68)})
    table("Readout threshold",{"switch on |D|<1.21 within S":exact},z["S"]&(abs(z["D"])<1.21),
          {"switch on |D|<1.21 within S":(">",.60)})
    # Start-level resampling, retaining outcome and membership together.
    u=weights(len(p))
    d=exact[t].mean()-exact[~t].mean()
    sampled=(u@(t*exact))/(u@t)-(u@(~t*exact))/(u@~t)
    print("T minus complement",d,np.percentile(sampled,[2.5,97.5]),">.50",d>.50)
    RESULT.append(("T vs complement",d>.50))
    i=np.arange(len(z["seed"]))
    a=z["arm"]
    k=z["k"]
    j=1-k
    w,m,v=z["duo"][i,a].transpose(1,0,2)
    b=1-.999**CUT
    def proxy(h):
        vhat=v.copy()
        for base in (6,8):
            vhat[i,base+h]=z["tail"][i,a,base+h]
        return RATE*np.linalg.norm(.001*w+m/(np.sqrt(vhat/b)+1e-8),axis=1)
    length=abs(proxy(j)-proxy(k))
    C=-np.sum(w[:,:2]*(w[:,8:]-w[:,6:8]),axis=1)
    vj=np.sqrt(v[i,8+j]/b)
    short=np.sqrt(z["tail"][i,a,8+j]/b)
    gain=2*RATE*p*z["q"][i,j]*(1/(short+1e-8)-1/(vj+1e-8))*scalar(C)
    proxyK=RATE*(z["B"]*z["E"])**2/(8192*(np.sqrt(v[i,2+3*k]/b)+1e-8))
    scores=dict(A=-z["A"],readout=-abs(z["D"]),tau=z["tau"],v=-z["ratioj"],
                P=proxyK,length=length,gain=gain,random=np.random.default_rng(1643001).random(len(i)))
    print("same coverage ranking within S, earlier ties, exact ordered switches")
    for name,score in scores.items():
        keep=np.flatnonzero(z["S"])
        sel=keep[np.argsort(-score[keep],kind="stable")[:t.sum()]]
        print(name,len(sel),int(exact[sel].sum()),"overlap with T",t[sel].sum())
    for h,name in ((j,"j"),(k,"k")):
        ratio=np.sqrt(z["duo"][i,1-a,2,8+h]/np.maximum(1.e-300,v[i,8+h]))
        quantile("other-prefix/native denominator "+name,ratio)
        quantile("recent/native denominator "+name,z["ratio"+name])
        quantile("T recent/native denominator "+name,z["ratio"+name][t])


def evolution(z,main,y):
    t,S,p,k=z["T"],z["S"],z["p"],z["k"]
    j=1-k
    i=np.arange(len(j))
    trace=main["trace"].tolist()
    ref={name:trace.index(name) for name in trace}
    q=main["probes"]
    arms=[ARMS.index(a) for a in trace]
    w=np.concatenate([q,main["w"][:,None,arms]],axis=1)
    metrics=strength(w,p,k)
    endpoint=np.concatenate([main["grid"],main["y"][:,None]],axis=1)
    hit=(endpoint==p[:,None,None]).astype(float)
    print("\nGrid of strict one-sided matches at",*PROBES)
    for group,mask in (("all",slice(None)),("T",t)):
        print(group)
        for name in ("N","C","O","R","Tj","Tk","Dj","Dk","Qj","Qk","Xj","Xk","j64","k64","j512","k512"):
            print(name,*hit[mask,:,ARMS.index(name)].sum(0).astype(int))
    print("Sign and readout timing within T. Fraction p*a_j<0, p*d_j>0, both signs changed.")
    for a in ("N","Tj","Tk","Qj","Xj"):
        left=metrics["A"][t,:,ref[a]]<0
        right=metrics["D"][t,:,ref[a]]>0
        print(a,"input",np.round(left.mean(0),4),"readout",np.round(right.mean(0),4),
              "both",np.round((left&right).mean(0),4))
    print("Mean A D E C H -D*H among T, by time")
    for a in ("N","Tj","Tk","Qj","Xj","Qk","Xk"):
        for u,step in enumerate(PROBES):
            print(a,step,*(f"{metrics[r][t,u,ref[a]].mean():.7g}" for r in ("A","D","E","C","H","F")))
    def diff(r,step):
        idx=PROBES.tolist().index(step)
        return metrics[r][:,idx,ref["Tj"]]-metrics[r][:,idx,ref["Tk"]]
    rows={"weak -D gain at 2048":-diff("D",2048),"strong -E gain at 2048":diff("E",2048),
          "weak A gain at 2048":diff("A",2048)}
    goals={name:(">",cut) for name,cut in zip(rows,(2.,1.,.10))}
    for stamp in (2048,3072):
        l=PROBES.tolist().index(stamp)
        rows[f"Y gap at {stamp}"]=hit[:,l,ARMS.index("Tj")]-hit[:,l,ARMS.index("Tk")]
        goals[f"Y gap at {stamp}"]=("abs<",.08)
    for stamp in (1600,2048):
        rows[f"higher -D H in Tj at {stamp}"]=diff("F",stamp)>0
        rows[f"higher C in Tk at {stamp}"]=diff("C",stamp)<0
        goals[f"higher -D H in Tj at {stamp}"]=(">",.75)
        goals[f"higher C in Tk at {stamp}"]=(">",.65)
        rows[f"dF at {stamp}"]=diff("F",stamp)
    table("H2b and H4 forecasted early changes in T",rows,t,goals)
    C=metrics["C"]
    print("H integral 80 vs 160 maximum abs change",
          max(abs(scalar(c)-scalar(c,160)).max() for c in np.array_split(C,16)))
    mask=S&(z["tau"]>=1)&(z["D"]<0)&(z["E"]<0)
    q=z["q"][i,j]
    m=z["duo"][i,z["arm"],1,8+j]
    x=m-q
    share=np.divide(q,m,out=np.zeros_like(m),where=m!=0)
    print("H3 S, tau>=1, D,E negative. n,zero m, p m>0, p q>0, p x>0",
          mask.sum(),(m[mask]==0).sum(),*((p[mask]*f[mask]>0).sum() for f in (m,q,x)))
    quantile("signed silent share",share[mask])
    table("H3 silent-state attribution at cut",{"mQ/m":share,
          "|mQ|/(|mQ|+|mX|)":abs(q)/np.maximum(1e-300,abs(q)+abs(x))},mask,{"mQ/m":(">",.60)})
    def eq(a,b):
        return (main["y"][:,ARMS.index(a)]==main["y"][:,ARMS.index(b)]).astype(float)
    rows={"Qj-N":y["Qj"]-y["N"],"Qj-Xj":y["Qj"]-y["Xj"],"Xj-N":y["Xj"]-y["N"],
          "Tj-Qj":y["Tj"]-y["Qj"],"Qj=Tj":eq("Qj","Tj"),"Xj=Tj":eq("Xj","Tj"),
          "Qj vs Xj reproducing Tj":eq("Qj","Tj")-eq("Xj","Tj"),
          "Qk-N":y["Qk"]-y["N"],"Xk-N":y["Xk"]-y["N"],"Qk-Xk":y["Qk"]-y["Xk"],
          "Qk=Tk":eq("Qk","Tk"),"Xk=Tk":eq("Xk","Tk"),
          "Tj-Tk":y["Tj"]-y["Tk"],"Tj-N":y["Tj"]-y["N"],"N-Tk":y["N"]-y["Tk"]}
    table("H3 Q vs complementary first moment through the selected denominator on T",rows,t,
          {"Qj-N":(">",.20,0),"Qj-Xj":(">",.15,0),"Qj vs Xj reproducing Tj":(">",0)})
    table("Same effects across all S with tau>=1 and both readouts favorable",rows,mask)


def alternate(z,main,alt):
    n=len(alt["seed"])
    mask=z["T"][:n]
    p=z["p"][:n]
    np.testing.assert_array_equal(z["seed"][:n],alt["seed"])
    y=summary(alt,p)
    table("H2 independent future after cut",{"alt Tj-Tk":y["Tj"]-y["Tk"],
          "Tj-N":y["Tj"]-y["N"],"N-Tk":y["N"]-y["Tk"],"O-R":y["O"]-y["R"],
          "O-C":y["O"]-y["C"],"TJ-TK":y["TJ"]-y["TK"],"Dj-Dk":y["Dj"]-y["Dk"],
          "Qj-Xj":y["Qj"]-y["Xj"]},goals={"alt Tj-Tk":(">",.25,0)})
    def side(name,repeat):
        d=alt if repeat else main
        return d["y"][:n,d["names"].tolist().index(name)]
    pairs={}
    for name in alt["names"]:
        pairs[name+" repeat disagreement"]=side(name,0)!=side(name,1)
    for a,b in [(0,0),(1,1),(0,1),(1,0)]:
        u,v=side("Tj",a),side("Tk",b)
        desc=f"Tj{a+1}−Tk{b+1}"
        pairs[desc+" Y gap"]=(u==p)*1.-(v==p)
        pairs[desc+" disagreement"]=u!=v
        pairs[desc+" ordered hit"]=(u==p)&(v==0)
    table("Independent and crossed suffix pairs",pairs)
    table("Independent and crossed suffix pairs on T",pairs,mask)
    scale=alt["scale"]
    q=(alt["random_y"]==p[:,None])*1.
    delta=q[:,0]-q[:,1]
    stronger=scale<1/128
    print("Randomized same-site factor j/k",q.sum(0),"range",scale.min(),scale.max())
    table("Common random scale",{"random j-k":delta,"random j-N":q[:,0]-y["N"],
          "N-random k":y["N"]-q[:,1]},goals={"random j-k":(">",.15,.05)})
    high=delta[stronger].mean()
    low=delta[~stronger].mean()
    draws=weights(n)
    diff=(draws@(delta*stronger))/(draws@stronger)-(draws@(delta*~stronger))/(draws@~stronger)
    print("q below vs above 1/128, counts, means, difference and 95% limits",
          stronger.sum(),(~stronger).sum(),high,low,high-low,np.percentile(diff,[2.5,97.5]),"pass",high>low)
    RESULT.append(("random scale order",high>low))
    events=alt["events"]
    print("Exact events by update, CUT included, absent at 16385")
    for i,name in enumerate(CORE):
        e=events[:,i]
        opened=e[:,2]<=16384
        warm=side(name,1)==0
        print(name,"N",len(e),"ever, warm, initial opening lasts through warmup, multiple new openings",
              opened.sum(),warm.sum(),np.sum(opened&(e[:,2]==e[:,5])),np.sum(e[:,6]>1))
        print("first A<0 D>0 bilateral, last uninterrupted A<0 D>0 bilateral median (including absent)",
              np.median(e[:,:6],axis=0))
        print("mixed readout same-input states and bilateral among them",e[:,8:].sum(0))
    warm=np.column_stack([side(name,1)==0 for name in CORE])
    fraction=events[:,:,7].sum()/warm.sum()
    print("all bilateral with opposite inputs and readouts",events[:,:,7].sum(),warm.sum(),fraction,
          ">.95",fraction>.95)
    RESULT.append(("opposite signs by warmup",fraction>.95))
    g=mask&(z["D"][:n]<0)&(z["E"][:n]<0)&warm[:,2]
    a,d,b=events[:,2,:3].T
    print("Alternate Tk T & negative D,E & final bilateral. N",g.sum(),"D first before/equal/after",
          np.sum(g&(d<b)),np.sum(g&(d==b)),np.sum(g&(d>b)))
    if g.any():
        table("Conditional timing of Tk, selected on eventual opening",
              {"first A before first bilateral":a<b,"first A before first D":a<d,
               "first D at first bilateral":d==b,"first B minus first A":b-a},g,
              {"first A before first bilateral":(">",.85),"first A before first D":(">",.70)})
        quantile("first bilateral minus first A in steps",(b-a)[g])
        RESULT.append(("median first B lag >32",np.median((b-a)[g])>32))


def route_report(z,main,route):
    index=np.flatnonzero(z["T"])[:len(route["seed"])]
    np.testing.assert_array_equal(z["seed"][index],route["seed"])
    y=summary(route,z["p"][index])
    rows={}
    for base in ("N-","Tj-"):
        for ref in ("base","other","norm","numerator","confidence","both"):
            rows[base+"direct minus "+ref]=y[base+"direct"]-y[base+ref]
        rows[base+"confidence minus base"]=y[base+"confidence"]-y[base+"base"]
        rows[base+"both minus base"]=y[base+"both"]-y[base+"base"]
    rows["Tj-base minus direct"]=y["Tj-base"]-y["Tj-direct"]
    table("H4 reciprocal shadow-readout input gradient on first T",rows,goals={
        "N-direct minus base":(">",.18,0),"N-direct minus other":(">",.12),
        "N-direct minus norm":(">",.12),"Tj-base minus direct":(">",.12,0)})
    print("timing on T at 2048 3072 5632 8192 12288. Mean A at 2048,4096-step exposure end,",
          "median integrated |correction| and maximal |shadow|")
    a=role(route["probes"][...,:2],1-z["k"][index])*z["p"][index,None,None]
    for u,name in enumerate(route["names"]):
        print(name,*np.sum(route["grid"][:,:,u]==z["p"][index,None],0),
              *(f"{x:.6g}" for x in (a[:,0,u].mean(),a[:,2,u].mean(),
                 np.median(route["stats"][:,u,1]),route["stats"][:,u,4].max())))
    np.testing.assert_array_equal(route["w"][:,[0,7]],main["w"][index][:,[0,ARMS.index("Tj")]])
    print("baseline paths bitwise identical, max scalar length error",route["stats"][:,:,3].max())


def follow_report(z,main,follow):
    n=len(follow["seed"])
    np.testing.assert_array_equal(follow["seed"],z["seed"][:n])
    p=z["p"][:n]
    summary(follow,p)
    g=follow["grid"]
    labels=main["y"][:n,[ARMS.index(q) for q in CORE]]
    labels=np.concatenate([labels[:,None,:],g],axis=1)
    h=1.*(labels==p[:,None,None])
    times=[16384,20480,24576,28672,32768]
    rows={}
    for r,time in enumerate(times):
        rows[f"Tj-Tk hit {time}"]=h[:,r,1]-h[:,r,2]
        rows[f"Tj-N hit {time}"]=h[:,r,1]-h[:,r,0]
        rows[f"N-Tk hit {time}"]=h[:,r,0]-h[:,r,2]
        print("t",time,"bilateral N Tj Tk",(labels[:,r]==0).sum(0),"new bilateral since warm",
              ((labels[:,0]!=0)&(labels[:,r]==0)).sum(0),"lost bilateral",
              ((labels[:,0]==0)&(labels[:,r]!=0)).sum(0))
    table("Stock continuation retaining own moments",rows)
    table("Stock continuation on T",rows,z["T"][:n])


def exceptions(z,main,route):
    print("\nExploratory checks after scoring")
    by_name=dict(zip(main["names"],main["y"].T))
    j,k=by_name["Tj"],by_name["Tk"]
    table("Paired probability of two strict winners",{"Tk minus Tj":1.*(k==0)-(j==0)})
    for name in ("Qj","j512","Dj","Ej"):
        print(name,"matches Tj exactly",np.sum(by_name[name]==j),len(j))
    print("Outliers, seed arm p S T side A D N Tj Tk")
    idx=((j!=k)&~((j==z["p"])&(k==0)))|(z["S"]&(j!=z["p"]))
    for i in np.flatnonzero(idx):
        print(*(z[key][i] for key in ("seed","arm","p","S","T","side","A","D")),
              by_name["N"][i],j[i],k[i])
    chosen=np.flatnonzero(z["T"])[:len(route["seed"])]
    p=z["p"][chosen]
    weak=1-z["k"][chosen]
    w=route["probes"]
    A=role(w[...,:2],weak)*p[:,None,None]
    D=role(w[...,8:]-w[...,6:8],weak)*p[:,None,None]
    print("At end of transfer, signed shadow, actual D, mean A and A<0 count. Then D, A and A<0 at 8192")
    for i,name in enumerate(route["names"]):
        if name.endswith(("-base","-direct","-both")):
            print(name,(p*route["shadow"][:,i,0]).mean(),
                  *(v for u in (2,3) for v in (D[:,u,i].mean(),A[:,u,i].mean(),(A[:,u,i]<0).sum())))


def report(root):
    RESULT.clear()
    def read(name):
        data=dict(np.load(root/(name+".npz")))
        print("read",name,len(data["seed"]),digest(*data.values()))
        return data
    z=read("prefix")
    main=read("main")
    np.testing.assert_array_equal(z["seed"],main["seed"])
    print("First and last",z["seed"][[0,-1]],"U/D",np.bincount(z["arm"]),
          "S",z["S"].sum(),"T",z["T"].sum())
    print("Register and pointwise bootstrap",BOOT,DRAWS,"restarted by group size")
    np.testing.assert_array_equal(ARMS,main["names"])
    y=summary(main,z["p"])
    baseline(z,main,y)
    predict(z,main)
    evolution(z,main,y)
    for name,fn in (("alt",alternate),("route",route_report),("follow",follow_report)):
        if (root/(name+".npz")).exists():
            fn(z,main,read(name))
    print("\nRegistered challenges and subtests",len(RESULT),"misses",sum(not b for _,b in RESULT))
    print("Missed",", ".join(n for n,b in RESULT if not b) or "none")
    if (root/"route.npz").exists():
        exceptions(z,main,np.load(root/"route.npz"))


if __name__=="__main__":
    report(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
