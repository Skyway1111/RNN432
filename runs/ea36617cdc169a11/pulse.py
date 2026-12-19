"""Coherent and cancelling reallocations with the same |Δv| on each coordinate."""
from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np

from az import overlap as o
from edits import cross
from predict import forecast
from records import DEV,load,save
from train import cpp,initial,early,rates,NATIVE,rule

AGES=np.array([64,512,1024,2048,4096])
DOSE=.20
CROSS=np.array([2048,8192])
END=np.array([16384,18432,24576,32768])
LABEL=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])


def impulses(stock):
    """The paired separation of log(D0/D1) is exactly 2h for the unregularized D."""
    v=stock[:,2]
    ans=np.repeat(stock[:,None],4,1)
    tau=np.tanh(2*DOSE)
    for j in [0,6,8]:
        a,b=v[:,j:j+2].T
        den=(a+b)+np.sqrt((a+b)**2-4*tau*tau*a*b)
        h=np.divide(2*tau*a*b,den,out=np.zeros_like(a),where=den>0)
        step=h[:,None]*LABEL[:,int(j>0)]
        ans[:,:,2,j]-=step
        ans[:,:,2,j+1]+=step
    np.testing.assert_allclose(ans[:,:,2].sum(-1), np.tile(v.sum(-1)[:,None],(1,4)),rtol=1.e-14)
    assert np.min(ans[:,:,2])>=0
    return ans


def swapped(stock):
    return np.stack([cross(stock,k) for k in ["V","M","R"]],1)


def product(w):
    return abs(w[...,:2]*(w[...,8:]-w[...,6:8]))


def response(w):
    z=product(w)
    f=z[...,0]/np.maximum(1.e-30,z.sum(-1))
    return np.where(o.oriented(w),f,.5)


def score0(w):
    # One population gradient call at each W0, no training data.
    g=np.zeros((len(w),2,10))
    cpp().population(len(w),np.ascontiguousarray(w),rule(),g)
    v=g[:,0]**2+(g[:,1]-g[:,0]**2)/1024
    return g[:,0],v


def predict(seed):
    root=initial(seed)
    g,v0=score0(root[:,0])
    state=root
    t=0
    forecasts=[]
    young=None
    for age in AGES:
        state=early(state,t,age)
        t=age
        if age==2048:
            young=early(swapped(state).reshape(-1,3,10),age,4096)
        z=impulses(state).reshape(-1,3,10)
        forecasts.append(early(z,age,4096) if age<4096 else z)
    allstates=np.concatenate([state,*forecasts])
    w,_,valid=forecast(allstates,4096,END)
    p=np.concatenate([w[:len(seed),None],w[len(seed):].reshape(len(AGES),len(seed),4,len(END),10).transpose(1,0,2,3,4).reshape(len(seed),-1,len(END),10)],1)
    ok=valid[len(seed):].reshape(len(AGES),len(seed),4).transpose(1,0,2)
    w1,_,h1=forecast(young,4096,END)
    late=swapped(early(state,4096,8192)).reshape(-1,3,10)
    w2,_,h2=forecast(late,8192,END)
    q=np.concatenate([q.reshape(len(seed),3,len(END),10) for q in [w1,w2]],1)
    vok=np.stack([q.reshape(len(seed),3) for q in [h1,h2]],1)
    return dict(seed=seed,init=root[:,0],first=g,v=v0,forecast=p,ok=ok,age=AGES,
                taps=END,sign=LABEL,swaps=q,swapok=vok,baseok=valid[:len(seed)])


def run_one(seed,w,stream):
    changes=1+4*len(AGES)
    k=changes+3*len(CROSS)
    order=[0]
    reference=[]
    state=np.zeros((k,3,10))
    state[0,0]=w
    arms=1
    info=np.zeros((k,7))
    opt=np.tile(np.array(NATIVE,np.int32),(k,1))
    rng=np.random.default_rng([int(seed),stream])
    cuts=[]
    out=[]
    t=0
    for stop in sorted({*AGES,*CROSS,*END}):
        while t<stop:
            n=min(256,stop-t)
            x=rng.standard_normal((n,2,1024))
            cpp().run(n,arms,rates()[t:],x,state,opt,info)
            t+=n
        if stop in AGES:
            cuts.append(state[0].copy())
            state[arms:arms+4]=impulses(state[:1])[0]
            j=1+4*list(AGES).index(stop)
            order.extend(range(j,j+4))
            arms+=4
        if stop in CROSS:
            reference.append(state[0].copy())
            state[arms:arms+3]=swapped(state[:1])[0]
            j=changes+3*list(CROSS).index(stop)
            order.extend(range(j,j+3))
            arms+=3
        if stop in END:
            assert arms==k
            out.append(state[np.argsort(order),0].copy())
    x=np.stack(out,1)
    late=state[np.argsort(order)][[0,9,12,changes]]
    return np.stack(cuts),x[:changes],np.stack(reference),x[changes:],late


def simulate(data,n,stream):
    cpp()
    rates()
    results=[]
    def one(j):
        return run_one(data["seed"][j],data["init"][j],stream)
    with ThreadPoolExecutor(1) as pool:
        for j in range(0,n,2):
            fut=pool.submit(one,j+1) if j+1<n else None
            results.append(one(j))
            if fut:
                results.append(fut.result())
    cuts,path,ref,swaps,late=[np.stack(q) for q in zip(*results)]
    return dict(seed=data["seed"][:n],cuts=cuts,w=path,ref=ref,swaps=swaps,late=late)


def channels(x):
    p=x[:,1:].reshape(len(x),len(AGES),4,*x.shape[2:])
    return p[:,:,0]-p[:,:,3],p[:,:,1]-p[:,:,2]


def pilot(n):
    d=predict(np.arange(2380000,2380000+n))
    a=simulate(d,n,3)
    for w in (d["forecast"],a["w"]):
        f=response(w)
        print("count oriented",o.oriented(w[:,0,-1]).sum())
        for u in channels(f):
            print("mean",u.mean(0).round(4),"sd",u.std(0).round(4))
    for q,y in zip(channels(response(d["forecast"])),channels(response(a["w"]))):
        print("end nmse",(((q-y)**2).sum(0)/(y*y).sum(0))[:,-1])
    print("unstable forecast count",(~d["ok"]).sum((0,2)))


if __name__=="__main__":
    mode=sys.argv[1]
    if DEV:
        pilot(int(sys.argv[-1]))
    elif mode=="freeze":
        save("pulsep",**predict(np.arange(2385000,2385256)))
    elif mode=="run":
        d=load("pulsep")
        from chunks import collect
        def part(cut):
            z={k:d[k][cut] for k in ["seed","init"]}
            return simulate(z,len(z["seed"]),3)
        collect("pulse",d["seed"],part)
    elif mode=="repeat":
        save("pulse2",**simulate(load("pulsep"),48,4))
