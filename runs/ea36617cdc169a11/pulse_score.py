"""Causal sensitivity before overlap, and an independent moment swap."""
import numpy as np

from az import overlap as o, tiny
from pulse import AGES,CROSS,END,DOSE,channels,impulses,response,product
from records import load
from scores import corr,fmt,Boot,fscore
from branch_score import parity_controls,ratio


def bias_score(v):
    return -.5*(np.log(v[..., :2].clip(1.e-30))+np.log(v[..., 8:].clip(1.e-30)))


def sep(v):
    return v[...,0]-v[...,1]


def audit(cuts):
    x=cuts.reshape(-1,3,10)
    p=impulses(x)
    v=p[:,:,2]
    err=v-x[:,None,2]
    tot=np.max(abs(err[:,:,:2].sum(-1)))
    rows=np.max(abs(err[:,:,6:].reshape(len(x),4,2,2).sum(-1)))
    amp=np.max(np.ptp(abs(err),axis=1))
    log=sep(bias_score(v))
    m=(v[:,:,[0,1,8,9]]>0).all((1,2))
    dose=np.max(abs(log[m,0]-log[m,3]-4*DOSE))
    null=np.max(abs(log[m,1]-log[m,2]))
    print("v edits max |sum| input and readout, |Δv| mismatch, errors in log mobility dose and zero, singular pairs",
          fmt([tot,rows,amp,dose,null,(~m).sum()]))
    assert max(tot,rows,amp,dose,null)<1.e-12
    return np.linalg.norm(err[:,0],axis=1).reshape(cuts.shape[:2])


def earliest(q,w,d,boot):
    init=q["init"]
    pred=q["forecast"][:,0,-1]
    ok=o.oriented(w)
    truth=response(w)[ok]-.5
    a=init[:,:2]
    p=init[:,6:8]-init[:,8:]
    raw=np.log(product(init).clip(1.e-30))
    g=q["first"]
    v0=bias_score(q["v"])
    teach=tiny.teacher(init)
    def naive(t):
        return -(np.log(abs(t[:,:2]).clip(1.e-30))+np.log(abs(t[:,8:]).clip(1.e-30)))
    marks={"V0":sep(v0),"mean":sep(naive(g)),"teacher":sep(naive(teach)),
           "V64":sep(bias_score(d["cuts"][:,0,2])),"inv-prod":-sep(raw),"inv-input":-sep(abs(a)),
           "inv-readout":-sep(abs(p)),"q":sep(abs(a+p/2)),"inv-norm":-sep(a*a+.5*p*p),
           "trajectory":response(pred)-.5}
    bb=Boot(ok.sum(),2395011)
    hits={k:(t[ok]*truth>0).astype(float) for k,t in marks.items()}
    print("P5 one angular moment at W0 vs controls. physical unit wins among",ok.sum(),"oriented endpoints.")
    for k,t in marks.items():
        print(k,"hits",int(hits[k].sum()),"corr",fmt(corr(t[ok],truth)))
    bb.report("P5 V0 hit",hits["V0"],gt=.60)
    bb.report("P5 V0 vs inverse product",hits["V0"]-hits["inv-prod"])
    bb.report("P5 V0 vs q",hits["V0"]-hits["q"])
    bb.report("P5 blind trajectory",hits["trajectory"],gt=.86)
    boot.report("P5 unconditional physical share MAE, nonoriented .5",abs(response(pred)-response(w)))
    print("predicted incorrectly oriented",np.sum(o.oriented(pred)!=ok),"no valid forecast",sum(~q["baseok"]))


def scores(d,q,rep=False):
    n=len(d["seed"])
    bb=Boot(n,2395012 if rep else 2395010)
    np.testing.assert_array_equal(q["seed"][:n],d["seed"])
    print("P5 independent starts" if not rep else "P5 another suffix and prefix, same W0 subset",
          n,"endpoint",END[-1],"nominal pulse ages",fmt(AGES))
    mag=audit(d["cuts"])
    print("average raw v distance",fmt(mag.mean(0)))
    if not rep:
        earliest(q,d["w"][:,0,-1],d,bb)
    print("unformed or invalid pulse forecasts per age, arm",np.sum(~q["ok"][:n],0))
    y=response(d["w"])
    f=response(q["forecast"][:n])
    u,v=channels(y)
    pred,alt=channels(f)
    ok=o.oriented(d["w"])
    for t,label in enumerate(END):
        print("age",label,"aligned, cancelling, predicted, predicted cancelling",fmt(u[:,:,t].mean(0)),
              fmt(v[:,:,t].mean(0)),fmt(pred[:,:,t].mean(0)),fmt(alt[:,:,t].mean(0)))
    a,b,p,h=[z[:,:,-1] for z in (u,v,pred,alt)]
    good=ok[:,:, -1][:,1:].reshape(n,len(AGES),4)
    print("aligned split sign flips, support changes, cancelling flips, support changes")
    yend=y[:,1:,-1].reshape(n,len(AGES),4)-.5
    print(*[(yend[:,:,j]*yend[:,:,k]<0).sum(0) for j,k in [(0,3)]],
          (good[:,:,0]!=good[:,:,3]).sum(0),(yend[:,:,1]*yend[:,:,2]<0).sum(0),(good[:,:,1]!=good[:,:,2]).sum(0))
    for i,t in enumerate(AGES):
        goal=.055 if t in [1024,2048] and not rep else None
        bb.report("P5 at "+str(t)+" aligned",a[:,i],gt=goal)
        bb.report("at "+str(t)+" cancelling",b[:,i])
        bb.report("P5 at "+str(t)+" aligned−cancelling",a[:,i]-b[:,i],gt=goal)
        print("at",t,"r and MSE/zero aligned and cancelling",fmt([corr(p[:,i],a[:,i]),ratio(p[:,i]-a[:,i],a[:,i]),
                                                                      corr(h[:,i],b[:,i]),ratio(h[:,i]-b[:,i],b[:,i])]))
    ix=np.isin(AGES,[1024,2048])
    for t,lim in [(64,.035),(4096,.018)]:
        bb.report("P5 mean 1024,2048 vs "+str(t),a[:,ix].mean(1)-a[:,list(AGES).index(t)],gt=lim if not rep else None)
    bb.report("P5 aligned peak MSE / zero",(p[:,ix]-a[:,ix])**2,a[:,ix]**2,lt=.45 if not rep else None)
    # Controls stay within the opposite seed parity, including raw rms dose at the actual cut.
    W=q["init"][:n]
    m,r=parity_controls(q["seed"][:n],np.c_[W,abs(W),np.log(q["v"][:n].clip(1e-18)),q["first"][:n]],a)
    const=np.empty_like(a)
    scale=np.empty_like(a)
    for train in (d["seed"]%2==0,d["seed"]%2==1):
        const[~train]=a[train].mean()
        scale[~train]=mag[~train]*np.sum(a[train]*mag[train])/np.sum(mag[train]**2)
    for k,t in dict(W0=p,clock=m,constant=const,linear_size=scale,ridge=r).items():
        print(k,"all ages MSE/zero, 1024/2048 MSE/zero, within-age r",
              fmt([ratio(t-a,a),ratio((t-a)[:,ix],a[:,ix]),corr(t-t.mean(0),a-a.mean(0))]))
    print("largest absolute forecast misses at 1024/2048")
    worst=abs(a-p)[:,ix].max(1)
    for i in np.argsort(-worst)[:5]:
        print(d["seed"][i],fmt(a[i,ix]),fmt(p[i,ix]),"base oriented",ok[i,0,-1],"all arms formed",good[i,ix].all())
    return a


def swap(d,q,rep=False):
    n=len(d["seed"])
    enrolled=[]
    success=[]
    for j,age in enumerate(CROSS):
        term=list(END).index(age+16384)
        m=np.array([o.eligible(t) for t in d["ref"][:,j,0]])
        enrolled.append(m)
        bb=Boot(m.sum(),2395020+j)
        base=d["w"][:,0,term]
        u0=q["forecast"][:n,0,term]
        s=slice(3*j,3*j+3)
        w=d["swaps"][:,s,term]
        p=q["swaps"][:n,s,term]
        flips=(fscore(base)[:,None]-.5)*(fscore(w)-.5)<0
        success.append(flips[:,0])
        guess=(fscore(u0)[:,None]-.5)*(fscore(p)-.5)<0
        print("P6 cross t",age,"+16384 eligible",m.sum(),"orientation losses",np.sum(~o.oriented(w[m]),0),
              "flip count",flips[m].sum(0),"W0-pred",guess[m].sum(0),"correct",np.sum(flips[m]==guess[m],0))
        if not rep:
            bb.report("P6 v flip",flips[m,0],gt=.50 if j==0 else None,lt=.15 if j else None)
            for col,label in [(1,"m"),(2,"R")]:
                bb.report("P6 v−"+label+" flips",flips[m,0].astype(float)-flips[m,col],gt=.40 if j==0 else None)
        for t in [term,len(END)-1]:
            a=fscore(d["swaps"][:,s,t])-fscore(d["w"][:,0,t])[:,None]
            b=fscore(q["swaps"][:n,s,t])-fscore(q["forecast"][:n,0,t])[:,None]
            print("t",END[t],"conditional MAE change in f and forecast MSE/zero",
                  fmt(abs(a[m]).mean(0)),fmt([ratio((a-b)[m,k],a[m,k]) for k in range(3)]))
    m=enrolled[0]&enrolled[1]
    print("both cuts eligible",m.sum())
    Boot(m.sum(),2395023).report("P6 paired young−mature v reversal",success[0][m].astype(float)-success[1][m],
                                  gt=.35 if not rep else None)


if __name__=="__main__":
    q=load("pulsep")
    for rep in [False,True]:
        d=load("pulse2" if rep else "pulse")
        u=scores(d,q,rep)
        swap(d,q,rep)
        if rep:
            print("independent streams paired r by age",fmt([corr(v[:len(u),i],u[:,i]) for i in range(len(AGES))]))
        else:
            v=u
