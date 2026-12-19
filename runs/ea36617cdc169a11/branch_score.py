"""Dose, transfer, competing mechanisms and timing on held forks."""
import sys
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize_scalar, isotonic_regression

from az import centers as c, overlap as o
from edits import orient
from records import stats,load
from scores import Boot,corr,fmt

KEYS={"real2048":2395001,"real8192":2395002,"sym2048":2395003,"sym8192":2395005}
PAIRS=["D","X","Y","G","V","with","against"]


def ratio(a,b):
    return np.sum(a*a)/np.sum(b*b)


def quantities(w):
    vals=list(stats(w))
    ok=o.oriented(w)
    for v in [0,2,3]:
        vals[v]=np.where(ok,vals[v],0.)
    vals[1]=np.where(ok,vals[1],.5)
    return vals


def parity_controls(seed,X,y):
    mean,ridge=np.empty_like(y),np.empty_like(y)
    for m in (seed%2==0,seed%2==1):
        z=y[~m].reshape((~m).sum(),-1)
        a=((X-X[~m].mean(0))/X[~m].std(0).clip(1e-9)).clip(-12,12)
        h=a[~m]
        beta=np.linalg.solve(h.T@h+np.eye(h.shape[1]),h.T@(z-z.mean(0)))
        mean[m]=z.mean(0).reshape(y.shape[1:])
        ridge[m]=mean[m]+(a[m]@beta).reshape(ridge[m].shape)
    return mean,ridge


def forecast_errors(q,boot,h,w,idx):
    init=q["init"]
    n=len(init)
    seed=q["seed"]
    t,mm,v=c.pack(init[:,0],int(q["age"]))
    A,B,lam,ctr=c.coord(t)
    z=np.log(A/B)
    X=np.c_[t,ctr,np.log(np.c_[A,B,lam,v].clip(1e-14)),mm/(np.sqrt(v)+1e-8),
            z,z*z,z**3,np.tanh(z),np.tanh(2*z)]
    src=init[:,:,0]
    ph=q["forecast"][:,:,h]
    a=[idx(k+"+") for k in PAIRS]
    b=[idx(k+"-") for k in PAIRS]
    def pairs(v):
        return v[:,a]-v[:,b]
    r=orient(init[:,0])[:,2:6]
    def recurrent(value):
        return value[np.arange(n)[:,None,None],np.arange(value.shape[1])[None,:,None],r[:,None,:]]
    f0=quantities(src)
    for label,extract in [("f",lambda W:quantities(W)[1]),("R",recurrent)]:
        y=pairs(extract(w))
        p=pairs(extract(ph))
        raw=pairs(extract(src))
        mean,ridge=parity_controls(seed,X,y)
        options=dict(law=p,initial=raw,opposite_mean=mean,opposite_ridge=ridge)
        scaled=np.empty_like(raw)
        for m in (seed%2==0,seed%2==1):
            if label=="R":
                gain=np.sum(y[~m]*raw[~m])/np.sum(raw[~m]**2)
                scaled[m]=gain*raw[m]
            else:
                def objective(g):
                    return np.mean((pairs(expit(g*f0[0]))[~m]-y[~m])**2)
                ans=minimize_scalar(objective,bounds=(0,20),method="bounded")
                scaled[m]=pairs(expit(ans.x*f0[0]))[m]
        options["scalar"]=scaled
        print(label,"+16384 signed D X Y G V with against contrasts. NMSE/zero, corr, centered corr, by arm")
        for k,t0 in options.items():
            cov=corr(t0-t0.mean(0),y-y.mean(0))
            print(k,fmt([ratio(t0-y,y),corr(t0,y),cov]),fmt([ratio(d-v,v) for d,v in zip(t0.swapaxes(0,1),y.swapaxes(0,1))]))
        boot.report("P2 "+label+" paired contrast MSE/zero",(p-y)**2,y**2,lt=.18)
        if label=="f":
            sat=np.empty(n)
            for m in (seed%2==0,seed%2==1):
                t0=np.flatnonzero(~m)
                t0=t0[np.argsort(abs(z[t0]))]
                fit=isotonic_regression(y[t0,0],increasing=False).x
                sat[m]=np.interp(abs(z[m]),abs(z[t0]),fit)
            print("D fraction contrast squared error, relative to monotone by |z|",fmt(ratio(p[:,0]-y[:,0],sat-y[:,0])))
            print("X minus Y NMSE/zero",fmt(ratio((p[:,1]-p[:,2])-(y[:,1]-y[:,2]),y[:,1]-y[:,2])))


def report(key):
    print("P2/3",key)
    q=load(key+"p")
    d=load(key)
    np.testing.assert_array_equal(q["seed"],d["seed"])
    names=list(q["names"])
    idx=names.index
    sym=key.startswith("sym")
    q["age"]=age=int(key.removeprefix("sym" if sym else "real"))
    n=len(d["seed"])
    boot=Boot(n,KEYS[key])
    hz=list(q["horizons"])
    h=hz.index(16384)
    raw=q["init"][:,:,0]
    w=d["w"]
    ph=q["forecast"]
    info=d["info"]
    print("n, arms, failed forecasts, non-enrollments after edits, disabled, maximum step norm error, total arm steps, orientation losses",
          n,len(names),(~q["ok"]).sum(),(~q["valid"]).sum(),fmt([info[:,:,3].sum(),info[:,:,4].max(),info[:,:,5].sum(),info[:,:,6].sum()]))
    mass=o.mass(raw.reshape(-1,10),np.broadcast_to(raw[:,0:1],raw.shape).reshape(-1,10))
    print("max edit decision and strict mismatch",fmt(mass[:,3:5].max(0)))
    for sign in ["+","-"]:
        distance=lambda name:np.linalg.norm(raw[:,idx(name+sign)]-raw[:,0],axis=1)
        print("D",sign,"mean distance, G and C max deviation",fmt([distance("D").mean(),abs(distance("D")-distance("G")).max(),abs(distance("D")-distance("C")).max()]))
    z,f,x,y,S=quantities(w)
    p,pf,px,py,ps=quantities(ph)
    z0,f0,x0,y0,S0=quantities(raw)
    def gain(tag,v=z):
        return (v[:,idx(tag+"+")]-v[:,idx(tag+"-")])/.4
    arms=["D","X","Y","G","C","V","J","with","against"]
    if sym:
        arms+=[k[:-1] for k in names if k.endswith("+") and k[:-1] not in arms]
    print("log odds gain vs ±.2 at",*hz,"then predicted at +16384 and last, final f gain vs ±.2 balanced, final S")
    for k in arms:
        a=gain(k)
        u=gain(k,p).mean(0)
        ff=gain(k,f).mean(0)*.4/(2*expit(.2)-1)
        print(k,fmt(a.mean(0)),fmt([u[h],u[-1],ff[-1],S[:,idx(k+"+"),-1].mean()]))
    print("2x2 response of x and y to X,Y. Input-log and readout-log slopes. Average map, eigenvalues, predicted eigenvalues, gauge norm transfer")
    def empirical(a,b):
        return np.stack([np.stack([gain(k,t) for k in ["X","Y"]],-1) for t in [a,b]],-2)
    actual=empirical(x,y)
    pred=empirical(px,py)
    for j,h0 in enumerate(hz):
        am,pm=actual[:,j].mean(0),pred[:,j].mean(0)
        g=np.hypot(gain("G",x)[:,j],gain("G",y)[:,j])/np.hypot(gain("G",x0),gain("G",y0))
        print(h0,fmt(am),fmt(np.sort(np.linalg.eigvals(am).real)),fmt(np.sort(np.linalg.eigvals(pm).real)),fmt(g.mean()))
    # Signed gain on the original split scale, allowing for different baselines.
    y0d=gain("D",f0)
    boot.report("D actual f gain +16384",gain("D",f)[:,h]/y0d)
    boot.report("P2 D gain +16384",gain("D")[:,h],gt=1.10 if age==8192 else None)
    boot.report("D gain +2048",gain("D")[:,hz.index(2048)],lt=.8 if sym and age==2048 else None)
    for k in ["G","C"]:
        boot.report("P2 D−|"+k+"| +16384",gain("D")[:,h]-abs(gain(k)[:,h]),gt=.5 if age==8192 else None)
    boot.report("P2 X−Y final",gain("X")[:,-1]-gain("Y")[:,-1],gt=(.30 if sym else .10) if age==8192 else None)
    boot.report("V−J +4096",gain("V")[:,hz.index(4096)]-gain("J")[:,hz.index(4096)],
                gt=(.30 if age==2048 else -.13) if sym else None,lt=.13 if sym and age==8192 else None)
    boot.report("with−against +16384",gain("with")[:,h]-gain("against")[:,h],gt=1.20 if sym and age==2048 else None)
    print("D sign sensitivity to original split. initial |z| quartile, count, final log gain, actual f gain, attenuated fraction")
    for ix in np.array_split(np.argsort(abs(z0[:,0])),4):
        v=gain("D")[ix,-1]
        print(fmt([np.mean(abs(z0[ix,0])),len(ix),v.mean(),(gain("D",f)[ix,-1]/y0d[ix]).mean(),np.mean(v<1.)]))
    if sym:
        dh=gain("D")[:,h]
        boot.report("P2 drop−double +16384",gain("drop")[:,h]-gain("double")[:,h],gt=.60 if age==2048 else None)
        boot.report("symmetric no pulse |z| final",abs(z[:,0,-1]))
        for k in ["U0","R0","U-","R+","both","U+","R-","law","viaP","viaA","Ulen","Rlen","Ufix","Rfix"]:
            b=gain(k)[:,h]
            boot.report("P3 "+k+" gain +16384",b,lt=1. if k in ["U-","R+","both"] and age==8192 else None)
            if k in ["U0","R0"]:
                boot.report("P3 D−"+k+" +16384",dh-b,gt=.10 if age==8192 else None)
        boot.report("P3 D−law +16384",dh-gain("law")[:,h],lt=.30 if age==8192 else None,gt=-.30 if age==8192 else None)
        boot.report("P3 dist(U−)-dist(U+) +16384",abs(dh-gain("U-")[:,h])-abs(dh-gain("U+")[:,h]),gt=0 if age==8192 else None)
        for k in ["U","R"]:
            boot.report("P3 "+k+"len−fix +16384",gain(k+"len")[:,h]-gain(k+"fix")[:,h],gt=.25 if age==8192 else None)
        for k in ["viaP","viaA"]:
            boot.report("P3 D−"+k+" final",gain("D")[:,-1]-gain(k)[:,-1],gt=.35 if age==8192 else None)
        print("P3 gain MSE divided by departure from one (D and update changes, excluding matched-length)")
        checks=["D","U0","R0","U-","U+","R-","R+","both","viaP","viaA","law","drop","double","sham"]
        for j,k in enumerate(hz):
            u,v=[np.stack([gain(tag,obs)[:,j] for tag in checks],1) for obs in [z,p]]
            print(k,fmt([ratio(u-v,u-1),ratio(u-v,u-u.mean(0)),corr(u,v)]))
        print("paths N, U0 and R0 incl norm controls. cost length, dose, predicted direction agreement")
        for k in ["D","U0","R0","Ulen","Ufix","Rlen","Rfix"]:
            j=[idx(k+s) for s in ["+","-"]]
            print(k,fmt([*info[:,j,:3].mean((0,1)),np.mean(z[:,j,-1]*p[:,j,-1]>0)]))
    else:
        forecast_errors(q,boot,h,w[:,:,h],idx)
        print("unchanged W initially. final mean |f−.5|, predicted, flips vs ordinary, mean S, W distance, R contrast MSE/zero, angular error, total length, dose")
        k0=idx("start")
        mag=abs(f[:,:,-1]-.5)
        for j,k in enumerate(names[:idx("D-")]):
            obs=w[:,j,-1]-w[:,0,-1]
            est=ph[:,j,-1]-ph[:,0,-1]
            err=o.mass(w[:,j,-1],w[:,j,-1])[:,2].mean()
            print(k,fmt([mag[:,j].mean(),abs(pf[:,j,-1]-.5).mean(),(z[:,j,-1]*z[:,0,-1]<0).mean(),
                         S[:,j,-1].mean(),np.linalg.norm(obs,axis=-1).mean(),
                         ratio(obs[:,2:6]-est[:,2:6],obs[:,2:6]) if j else 0,err,*info[:,j,:2].mean(0)]))
        for k in ["U","R"]:
            boot.report("P3 |f−.5| start−"+k+"0 final",mag[:,k0]-mag[:,idx(k+"0")],gt=0 if age==8192 else None)
            boot.report("P3 |f−.5| "+k+"len−"+k+"0 final",mag[:,idx(k+"len")]-mag[:,idx(k+"0")],gt=.025 if age==8192 else None)


if __name__=="__main__":
    for case in sys.argv[1:] or KEYS:
        report(case)
