"""Where a pulse first grows along symmetric versions of real trajectories."""
import sys
import numpy as np

from az import overlap as o, centers as c
from edits import reference,shift,bias,orient,POWER
from law import critical
from predict import forecast
from train import initial, train, NATIVE, TMP
from records import DEV, save, load, stats

T=np.array([2048,2304,2560,2816,3072,3328,3584,3840,4096,4608,5120,5632,6144,7168,8192])
H=np.array([128,512,1024,2048])
ARM=["balanced","input_output","recurrent","both","reverse","drop","double","sham"]
D=.10


def intervention(x,t):
    b=reference(x,t)
    out=[]
    cfg=[]
    for case in ARM:
        for sign in [-D,D]:
            z=shift(b,t,sign,sign)
            d=-sign if case=="reverse" else sign
            if case not in ("balanced","recurrent"):
                z=bias(z,d,d)
            if case not in ("balanced","input_output"):
                r=orient(z)[:,2:6]
                z[:,2][np.arange(len(r))[:,None],r]*=np.exp(2*d*np.array([1.,0.,0.,-1.]))
            out.append(z)
            cfg.append(POWER[case] if case in ("drop","double","sham") else NATIVE)
    states=np.stack(out,1)
    assert np.all(o.oriented(states[:,:,0]))
    return states,np.array(cfg,np.int32)


def prefix(n):
    seed=np.arange(2380000,2380000+n) if DEV else np.arange(2386000,2386000+n)
    path,_=train(seed,initial(seed)[:,None],0,T,[NATIVE],8)
    save("time_prefix",seed=seed,state=path[:,0],t=T)


def start():
    d=load("time_prefix")
    good=np.array([[o.eligible(v[0]) for v in u] for u in d["state"]])
    m=good.all(1)
    return d["seed"][m],d["state"][m],good


def freeze():
    seed,w,valid=start()
    pred=[]
    for j,t in enumerate(T):
        states,cfg=intervention(w[:,j],t)
        n,k=states.shape[:2]
        p,en,ok=forecast(states.reshape(-1,3,10),t,t+H,np.tile(cfg,(n,1)),scheme="bridge",switch=t,block=64)
        z=stats(p)[0].reshape(n,len(ARM),2,len(H))
        th=c.pack(states[:,0],t)[0]
        A,B,lam,_=c.coord(th)
        pred.append((z,ok.reshape(n,k),A+B,lam[:,0]))
    z,status,S,L=[np.stack(x,1) for x in zip(*pred)]
    crit=np.array([[critical(s) for s in row] for row in S])
    save("timingp",seed=seed,t=T,h=H,arm=ARM,valid=valid,ok=status,z=z,S=S,lam=L,crit=crit)


def observe():
    seed,w,valid=start()
    d=load("timingp")
    np.testing.assert_array_equal(d["seed"],seed)
    out=[]
    for j,t in enumerate(T):
        states,cfg=intervention(w[:,j],t)
        p,info=train(seed,states,t,t+H,cfg,100+j)
        z=stats(p[:,:,:,0])[0].reshape(len(w),len(ARM),2,len(H))
        out.append((z,info[:,:,3:].sum(1)))
    z,info=[np.stack(x,1) for x in zip(*out)]
    save("timing",seed=seed,z=z,info=info)
    if DEV:
        for val in [d["z"],z]:
            g=contrast(val)
            print("mean λ",d["lam"].mean(0).round(2))
            for j,name in enumerate(ARM):
                y=g[:,:,j].mean(0)
                print(name,"512",y[:,1].round(4),"2048",y[:,3].round(4))


def contrast(z):
    return (z[:,:,:,1]-z[:,:,:,0])/(4*D)


if __name__=="__main__":
    stage=sys.argv[1]
    if stage in ("prefix","pilot"):
        prefix(int(sys.argv[-1]) if DEV else 192)
    if stage in ("freeze","pilot"):
        freeze()
    if stage in ("observe","pilot"):
        observe()
