"""Frozen panels and conditional rival computations. Each direction has disjoint validation contexts."""
import time
from functools import lru_cache

from study import *
from az.native import kernel, F64, I32, INT
from ctypes import c_double, c_long

DIRECTIONS, CONTEXTS, HALF = 24, 96, 256
METHODS = ("rank","g1","u4","r4","s2","s4","sobol2","sobol4","live2","live4")
MAIN = "s4"
M = METHODS.index(MAIN)


def models(dev=False):
    for b in range(1 if dev else len(NETS)):
        base = read_model(b)
        noise = rng(5400090 if dev else 5401000+b)
        for j in range(1 if dev else DIRECTIONS):
            z = noise.standard_normal(432)
            c = contexts(rng(5400091 if dev else 5402000+b,j), 9 if dev else CONTEXTS)
            for s, sigma in enumerate(SCALES):
                yield b, j, s, base+sigma*z, c


@lru_cache
def sobol(d):
    seed = rng(5406000,d)
    return qmc.Sobol(d,scramble=False,rng=seed).random_base2(12)


def point(w,c,budget,gen):
    # Each slot gets the same count, every band at least one point, remainder by exact band mass.
    m = (budget-1680)//(7*3200)
    band = masses(c)[:,0,:]*7
    raw = (m[:,None]-3)*band
    n = np.floor(raw).astype(int)+1
    n[np.arange(len(c)),np.argmax(band,axis=1)] += m-n.sum(1)
    assert n.min()>=1 and n.max()<=len(sobol(7))
    p,_=sample(w,c,n,gen,gates=False,sobol=sobol(7))
    return p, m*7*3200+1680


@lru_cache
def live_kernel():
    return kernel(Path("az/estimators/refine.cpp").resolve(), "sweep",
                  (INT, c_double, F64, F64, F64, F64, I32, c_long, F64, INT),
                  "-march=native", "-mprefer-vector-width=512", "-fno-math-errno")


def live(w,c,budget,gen):
    # Independent shifts for each (context,fourth slot). One balanced round is seven lines.
    n=(budget-4096)//(7*6500)
    assert n.min()>0 and n.max()<=len(sobol(6))
    length=n*7
    group=np.repeat(np.arange(len(c)),length)
    r=np.arange(len(group))
    slot=r%7
    j=(r-np.repeat(np.cumsum(length)-length,length))//7
    q=free_slots(c)[group,slot]
    ids=np.ascontiguousarray(c[:,:3][group],dtype=np.int32)
    shifts=gen.random((len(c),7,6))
    v=sobol(6)[j]+shifts[group,slot]
    v-=np.floor(v)
    x=np.zeros((len(group),10))
    x[r[:,None],ids]=c[group,3:]
    x[r,q]=c[group,5]
    free=np.ones_like(x,dtype=bool)
    free[r[:,None],ids]=False
    free[r,q]=False
    x[free]=ndtri(np.maximum(1e-300,v*ndtr(c[:,5])[group,None])).ravel()
    a=w[:16]
    R=np.ascontiguousarray(w[16:272].reshape(16,16).T)
    O=np.ascontiguousarray(w[272:].reshape(10,16).T)
    result=np.zeros((len(x),8))
    live_kernel()(len(x),9.,a,R,O,x,ids,2**48,result,0)
    assert (result[:,3]>0).all()
    out=np.empty((len(c),7,3))
    cost=np.empty(len(c))
    rounds=np.empty(len(c))
    start=0
    prob=masses(c)*7
    for i,count in enumerate(n):
        z=result[start:start+7*count].reshape(count,7,8)
        cumulative=np.cumsum(z[:,:,3].sum(1)+7*650)+4096
        k=cumulative.searchsorted(budget[i],side="right")
        rounds[i]=k-count
        cost[i]=budget[i] if k<count else cumulative[-1]
        out[i]=z[:k,:,:3].mean(0)/prob[i] if k else .5
        start+=7*count
    assert (out>=-1e-7).all() and (out<=1+1e-7).all()
    return out,cost,rounds


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def forecast_model(b,j,s,w,c,dev=False):
    pred,gate,work,times,over=[],[],[],[],[]
    for name in METHODS:
        start=time.perf_counter()
        if name in METHODS[:6]:
            p,g,cost=solve(w,c,name)
            # Include context unpacking, slot/band enumeration and aggregation.
            cost[:,1]+=1024
            gate.append(g)
        else:
            key=METHODS.index("s"+name[-1])
            seed=5400092 if dev else 5405000+b
            gen=rng(seed,j,s,METHODS.index(name))
            budget=work[key][:,:3].sum(1).astype(int)
            if name.startswith("sobol"):
                p,actual=point(w,c,budget,gen)
            else:
                p,actual,diff=live(w,c,budget,gen)
                over.append(diff)
            assert np.all(actual<=budget)
            cost=np.zeros((len(c),4))
            cost[:,0]=actual
        times.append(time.perf_counter()-start)
        work.append(cost)
        pred.append(p)
    return dict(w=w,c=c,p=np.array(pred),g=np.array(gate),cost=np.array(work),
                times=np.array(times),cut=np.array(over))


def reference_model(b,j,s,w,c,dev=False):
    p,g=[],[]
    for half in (0,1):
        gen=rng(5400093 if dev else 5403000+b,j,s,half)
        chunks=[sample(w,u,HALF,gen) for u in np.array_split(c,max(1,len(c)//12))]
        y,a=[np.concatenate(v) for v in zip(*chunks)]
        p.append(y)
        g.append(a)
    return dict(ref=np.array(p),active=np.array(g))


def preflight():
    start=time.perf_counter()
    for b,j,s,w,c in models(True):
        f=forecast_model(b,j,s,w,c,True)
        t=reference_model(b,j,s,w,c,True)
        print("forecast / reference",s,round(time.perf_counter()-start,3),digest(f['p']),digest(t['ref']))
        print("method,dev bias,charge,latency us (incl cold)")
        for i,name in enumerate(METHODS):
            print(name,round((cond(f['p'][i],c)-cond(t['ref'].mean(0),c)).mean(),5),
                  round(f['cost'][i,:,:3].sum(1).mean()),round(f['times'][i]/len(c)*1e6,1))
        assert np.isfinite(f["p"]).all() and np.isfinite(t["ref"]).all()
        check=forecast_model(b,j,s,w,c,True)
        for k in ["w","c","p","g","cost","cut"]:
            np.testing.assert_equal(f[k],check[k])
    print("deterministic preflight passed")


def path(name,i):
    return CACHE/f"{name}{i:04}.npz"


def phase(name,start="0",stop="9999"):
    func=forecast_model if name=="forecast" else reference_model
    total=time.perf_counter()
    hasher=hashlib.sha256()
    for i,(b,j,s,w,c) in enumerate(models()):
        if i<int(start) or i>=int(stop):
            continue
        data=func(b,j,s,w,c)
        np.savez(path(name,i),**data)
        for field,a in data.items():
            if field!="times":
                hasher.update(a.tobytes())
        if (i+1)%24==0:
            print(name,i+1,NETS[b],j,s,"wall",round(time.perf_counter()-total,3),"sha256",hasher.hexdigest())


def verify():
    for i,args in enumerate(models()):
        b,j,s,w,c=args
        if j:
            continue
        f=forecast_model(*args)
        t=reference_model(*args)
        for name,data in (("forecast",f),("truth",t)):
            with np.load(path(name,i)) as ref:
                for k,a in data.items():
                    if k!="times":
                        np.testing.assert_array_equal(ref[k],a)
        print("bitwise forecast & reference rerun",NETS[b],s,digest(f["p"]))
        counts=np.full((3,3),HALF,np.int32)
        p,g,x=sample(w,c[:3],counts,rng(5403000+b,j,s,0),return_x=True)
        q,h=independent(w,c[:3],counts,x)
        np.testing.assert_array_equal(t["ref"][0,:3],q)
        np.testing.assert_allclose(t["active"][0,:3],h,atol=1e-14,rtol=0)
    print("Independent NumPy recurrence agreed on",len(NETS)*2*3*21*HALF,"physical sequences")


if __name__=="__main__":
    arg=sys.argv[1]
    if arg in ("forecast","truth"):
        phase(*sys.argv[1:])
    else:
        globals()[arg]()
