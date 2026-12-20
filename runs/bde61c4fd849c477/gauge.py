"""Exploratory joint control for individual hidden scales, CE and optimizer clocks."""
import sys
import time
import numpy as np
from az.panel import choices
from probe import (A,R,O,I,panels,solve,plan,shared_v,split,rms,score,nll,center,logits)
from suffix import tracked
from study import HERE,load,rng,cost,digest
from inference import Bands

def activation(w,x):
    a,r,o=split(w.astype(float))
    h=np.zeros((len(x),16))
    power=np.zeros(16)
    for v in x.T:
        h=np.maximum(0,h@r.T+v[:,None]*a)
        power+=(h*h).mean(0)
    return h,np.sqrt(power/10)

def canonical(s,fit):
    x,y=fit
    h,p=map(np.array,zip(*(activation(w,x) for w in s[:,0])))
    target=rms(p[I])
    gain=target/p
    assert np.isfinite(gain).all() and np.min(gain)>0
    trial=np.zeros_like(s)
    trial[:,2]=shared_v(s)
    errors=[]
    for j,d in enumerate(gain):
        a,r,_=split(s[j,0].astype(float))
        v=trial[j,0]
        v[A]=a*d
        v[R]=(r*d[:,None]/d).ravel()
        fnew,energy=activation(v,x)
        # Check the transformed recurrence before measuring any effect.
        errors.append([np.max(np.abs(energy/target-1)),rms(fnew-h[j]*d)/rms(fnew)])
        v[O]=(10*solve(fnew,np.eye(10)[y]-.1)).ravel()
    arms,fac=plan(trial,fit)
    ref=arms[2]
    ce=np.array([nll(center(logits(w.astype(float),x),y)) for w in ref[:,0]])
    return ref,gain,np.array(errors),ce,fac[0,6]

def run(z,i):
    u,d,err,ce,level=canonical(z["release"][i],panels(i)[0])
    assert np.max(abs(ce-level))<1e-4 and np.max(err)<1e-4
    before=u.copy()
    tail=rng(i,2)
    weights=[u[:,0].copy()]
    rel=[]
    for a,b in [(0,32),(32,512),(512,2048)]:
        x=tail.standard_normal((b-a,10,1024),dtype="f")
        donor=tracked(u[I],8192+a,x)
        for j in range(2):
            m=tracked(u[j],8192+a,x,donor[:,0])
            rel.append(m[:,2].max())
        weights.append(u[:,0].copy())
    assert np.isfinite(u).all()
    # Identical, fresh validation rows throughout this comparison.
    test=np.vstack([np.random.default_rng(seed+i).normal(size=(16384,10)) for seed in [5658200,5658300]])
    w=np.stack([*weights,z["fork"][i,0],z["fork"][i,8]])
    choice,truth=choices(w,test)
    nvalid=(choice==truth).reshape(len(w),3,2,-1).sum(-1)
    scores=np.array([score(t.astype(float),test,truth) for t in before[:,0]])
    np.testing.assert_array_equal(scores[:,0],nvalid[0].sum(-1)/32768)
    return dict(matches=err,gains=d,traince=ce,level=level,relyoke=max(rel),scores=scores,
                counts=nvalid,reset=before,final=u)

def report(z):
    b=Bands(len(z["counts"]))
    print("Exploratory channelwise gauge × refit × CE × vI × m0 × R length.")
    print("N",len(z["counts"]),"5658200+i,5658300+i independent 16384 each, all times paired.")
    print("D range",z["gains"].min(),z["gains"].max(),"max after float32 relative RMS and identity errors",
          z["matches"].max((0,1)),"max yoke error",z["relyoke"].max())
    print("max |fit CE - target|",np.max(abs(z["traince"]-z["level"][:,None])))
    test=z["scores"][:,:,2]
    print("held CE means",test.mean(0),"E-H",b.point(test[:,0]-test[:,1]),"E-I",b.point(test[:,0]-test[:,2]))
    a=z["counts"].mean(-1)/16384
    for j,name in enumerate(["release","+32","+512","+2048","native +2048","refitY +2048"]):
        q=a[:,j]
        d=q[:,0]-q[:,1]
        print(name,q.mean(0),"E-H",b.point(d),"E-I",b.point(q[:,0]-q[:,2]),
              "I-H",b.point(q[:,2]-q[:,1]),"E>H",sum(d>0),
              "E-H by panel",(z["counts"][:,j,0]-z["counts"][:,j,1]).mean(0)/16384)
    d=a[:,:,0]-a[:,:,1]
    print("paired E−H +2048 joint minus native",b.point(d[:,3]-d[:,4]),"minus primary refitY",b.point(d[:,3]-d[:,5]))
    print("final digest",digest(z["final"]))

if __name__=="__main__":
    path=HERE/"gauge.npz"
    if sys.argv[1]=="report":
        report(load(path))
    else:
        z=load(HERE/"data.npz")
        if sys.argv[1]=="check":
            q=run(z,0)
            print("first joint check",q["matches"].max(),q["relyoke"],q["traince"],digest(q["final"]))
            cost()
        else:
            results=[]
            for i in range(int(sys.argv[1])):
                results.append(run(z,i))
                if (i+1)%10==0:
                    print("joint controls",i+1,flush=True)
                    cost()
            np.savez(path,**{k:np.array([v[k] for v in results]) for k in results[0]})
            cost()
