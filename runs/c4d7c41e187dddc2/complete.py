"""Exploratory whole-model extension. No validation inputs enter a forecast."""
from panel import *
from scipy.special import roots_jacobi, roots_legendre
from itertools import permutations
import subprocess

PLACES=np.array([(i,j,k) for i,j,k in permutations(range(10),3) if k>max(i,j)])
NCOPY=2
N=2**23
RULES=(1,2,4)
NODES=4


@lru_cache
def rule(n,a,b):
    z,v=roots_jacobi(n,b-1,a-1)
    return (z+1)*.5,v/v.sum()


@lru_cache
def grid(n):
    f,v=rule(n,7,4)
    r,w=rule(n,2,1)
    t,h=rule(n,1,1)
    wh=(v[:,None,None]*w[None,:,None]*h[None,None,:]).ravel()
    ff,rr,tt=[x.ravel() for x in np.meshgrid(f,r,t,indexing="ij")]
    upper=np.stack([-ndtri((1-ff)*rr*tt),-ndtri((1-ff)*rr),ndtri(ff)],1)
    c=np.column_stack([np.tile(PLACES,(len(upper),1)),np.repeat(upper,len(PLACES),axis=0)])
    return c,np.repeat(wh/len(PLACES),len(PLACES))


def product(w,n,variant):
    c,weight=grid(n)
    p,_,cost=solve(w,c,variant,gates=False)
    return cond(p,c)@weight,cost[:,:3].sum()+len(c)*1024+32768


def gap_law(u,nodes=96):
    # Conditional on U, integrate exact gap survival and density over the preceding rank.
    z,v=roots_legendre(nodes)
    x=u+(9-u)*(z+1)/2
    def phi(t): return np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    sf=lambda t:ndtr(-t)
    q=sf(u)
    coef=phi(x)*v*(9-u)/2/q**3
    params=[]
    for m in (3,2,1):
        edges=np.r_[np.array([0,.4,1,2])/(m*(phi(u)/q+.25)),9.]
        def calc(d):
            if m==3:
                return (sf(u+d)/q)**3,3*phi(u+d)*sf(u+d)**2/q**3
            y=x+d
            if m==2:
                return 3*coef@(sf(y)**2),6*coef@(sf(y)*phi(y))
            return 6*coef@((q-sf(x))*sf(y)),6*coef@((q-sf(x))*phi(y))
        surv=np.array([calc(d)[0] for d in edges])
        assert abs(surv[0]-1)<1e-11 and surv[-1]<1e-10
        for l,h,p in zip(edges[:-1],edges[1:],-np.diff(surv)/(surv[0]-surv[-1])):
            right=min(l+1,h)
            tilt=np.log(calc(l)[1]/calc(right)[1])/(right-l)-(l+right)/2
            params.append((l,h,tilt,p))
    return np.array(params)


@lru_cache
def gap_inputs(n):
    f,v=rule(n,7,4)
    us=ndtri(f)
    c=np.stack([us,us,us,us+2,us+1,us],1)
    lo=cuts(c,4)[:,0].copy()
    return list(zip(us,v,lo,[gap_law(u) for u in us]))


@lru_cache
def native():
    # Compile only the separate nine-factor solver. Conditional estimator stays byte-frozen.
    text=(ROOT/'shadow.cpp').read_text()
    assert text.count('J=7;')==1
    (CACHE/'expanded.cpp').write_text(text.replace('J=7;','J=9;'))
    subprocess.run(["g++","-std=c++17","-O3","-march=native","-mprefer-vector-width=512",
                    "-fno-math-errno","-ffp-contract=fast","-fPIC","-shared","-I",CACHE,
                    ROOT/'whole.cpp',"-o",CACHE/"whole.so"], check=True)
    fn=ct.CDLL(str(CACHE/'whole.so')).entire
    fn.argtypes=[P,c_double,P,P,P,P]
    fn.restype=None
    return fn


def gap(w,n):
    mean=0.
    cost=0
    for u,v,lo,params in gap_inputs(n):
        p=np.zeros(5040)
        bound=np.zeros(4)
        native()(ptr(w),u,ptr(lo),ptr(params),ptr(p),ptr(bound))
        assert p.min()>=0 and p.max()<=1
        mean+=v*p.mean()
        cost+=bound[:3].sum()+2*len(p)+1_000_000
    return mean,cost


def copies():
    for b in range(6):
        g=rng(5408100+b)
        for j in range(NCOPY):
            delta=g.normal(size=432)
            for s,sigma in enumerate(SCALES):
                yield b,j,s,read_model(b)+sigma*delta


def check():
    from az import panel
    gen=rng(5408000)
    w=read_model(0)+.002*gen.standard_normal(432)
    x=gen.standard_normal((8192,10))
    y,z=panel.choices(w,x)
    h=np.zeros((len(x),16))
    for a in x.T:
        h=np.maximum(0,h@w[16:272].reshape(16,16).T+a[:,None]*w[:16])
    np.testing.assert_array_equal((h@w[272:].reshape(10,16).T).argmax(1),y)
    np.testing.assert_array_equal(np.argsort(x,axis=1)[:,-2],z)
    print("whole FP64 recurrence check",len(x))
    for u,_,_,p in gap_inputs(NODES):
        delta=abs(p-gap_law(u,192)).max()
        print("gap-law quad check",u,delta)
        assert delta<1e-9
    assert len(PLACES)==240
    for n in RULES:
        c,v=grid(n)
        assert len(c)==240*n**3 and abs(v.sum()-1)<1e-12 and v.min()>0
    # A constant first-index winner has analytical probability 1/10.
    for estimate in (product(np.zeros(432),1,"s4"),gap(np.zeros(432),1)):
        print("constant first winner",estimate)
        assert abs(estimate[0]-.1)<1e-12
    start=time.perf_counter()
    for f in (lambda:product(w,2,"s4"),lambda:gap(w,2)):
        print("dev whole",f(),time.perf_counter()-start)


def forecast_whole():
    start=time.perf_counter()
    native()
    for i,(b,j,s,w) in enumerate(copies()):
        out=[]
        print("whole forecast",i,NETS[b],j,SCALES[s],end=" ")
        for f in [lambda:gap(w,NODES),*(lambda n=n:product(w,n,"s4") for n in RULES),
                  lambda:product(w,4,"rank")]:
            tick=time.perf_counter()
            pred,cost=f()
            elapsed=time.perf_counter()-tick
            out.append([pred,cost,elapsed])
            print(f"{pred:.8f}",end=" ")
        np.savez(path("whole",i),w=w,result=out)
        print("cumulative seconds",round(time.perf_counter()-start,1))
    forecasts=np.stack([np.load(path("whole",i))["result"][:,:2] for i,_ in enumerate(copies())])
    print("whole locked forecast SHA256",digest(forecasts))


def truth_whole():
    from az import panel
    data=[]
    for i,(b,j,s,w) in enumerate(copies()):
        f=np.load(path("whole",i))
        np.testing.assert_equal(f["w"],w)
        gen=rng(5408200+b,j,s)
        hits=np.zeros(2,int)
        for half in range(2):
            for _ in range(N//2//32768):
                y,z=panel.choices(w,gen.standard_normal((32768,10)))
                hits[half]+=(y==z).sum()
        data.append((*f["result"].T,hits))
        print("whole",NETS[b],j,SCALES[s],"hit halves",*hits,"error",np.round(f["result"][:,0]-hits.sum()/N,7))
    estim,cost,seconds,hits=[np.stack(v).reshape(6,NCOPY,2,-1) for v in zip(*data)]
    np.savez(CACHE/"whole.npz",est=estim,cost=cost,seconds=seconds,hits=hits)
    print("Exploratory whole-model panel. 2 new directions per base, 12 per scale. 95% descriptive bootstrap paired by direction within base.")
    print("scale name bias RMSE corrected MSE/iid p025 p975 meanwork median_s")
    draws=rng(5408300).integers(0,NCOPY,size=(20000,6,NCOPY))
    bases=np.arange(6)[None,:,None]
    y=hits.sum(-1,keepdims=True)/N
    v=y*(1-y)*N/(N-1)
    mse=(estim-y)**2-v/N
    iid=v/np.floor(cost/2880)
    boot=mse[bases,draws].mean((1,2))/iid[bases,draws].mean((1,2))
    for s,sigma in enumerate(SCALES):
        for m,name in enumerate(("independent-gaps","product1","product2","product4","rank4")):
            idx=(slice(None),slice(None),s,m)
            print(sigma,name,(estim-y)[idx].mean(),np.sqrt(max(0,mse[idx].mean())),
                  mse[idx].mean()/iid[idx].mean(),*np.quantile(boot[:,s,m],[.025,.975]),
                  cost[idx].mean(),np.median(seconds[idx]))
    print("max reference SE",np.sqrt(v.max()/N))


if __name__=="__main__":
    globals()[sys.argv[2]]()
