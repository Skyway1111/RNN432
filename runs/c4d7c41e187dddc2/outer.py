"""Post-hoc quadrature stress test on fresh models. Conditional law remains the frozen s4."""
from complete import *
from reuse import estimate, fast
from scipy.linalg import eigh_tridiagonal

OUTER_NAMES=("standard4","split4","split5")
SHIFT=5409500


def restricted(n,l,h):
    # Gaussian rule for Beta(7,4) restricted to [l,h]. The auxiliary rule integrates
    # all polynomials needed by the n-step recurrence exactly in real arithmetic.
    u,p=roots_legendre(16)
    x=l+(u+1)*(h-l)/2
    w=840*(h-l)/2*p*x**6*(1-x)**3
    alpha=[]
    beta=[]
    v=np.sqrt(w/w.sum())
    prev=np.zeros_like(v)
    for j in range(n):
        alpha.append(v@(x*v))
        z=(x-alpha[-1])*v-prev
        r=np.linalg.norm(z)
        prev=r*v
        v=z/r
        beta.append(r)
    f,Q=eigh_tridiagonal(alpha,beta[:-1])
    return f,w.sum()*Q[0]**2


@lru_cache
def splitgrid(n):
    # Allocate extra resolution near U=0, B=U and A=B without reading network responses.
    a,b=n-3,3
    f,v=[np.concatenate(values) for values in zip(restricted(a,0,.5),restricted(b,.5,1))]
    yr,wr=rule(n,2,2)
    yt,wt=rule(n,2,1)
    rr=1-yr**2
    tt=1-yt**2
    w=wr*2*(1+yr)/3
    wh=(v[:,None,None]*w[None,:,None]*wt[None,None,:]).ravel()
    F,R,T=[x.ravel() for x in np.meshgrid(f,rr,tt,indexing='ij')]
    top=np.stack([-ndtri((1-F)*R*T),-ndtri((1-F)*R),ndtri(F)],1)
    c=np.column_stack([np.tile(PLACES,(len(top),1)),np.repeat(top,len(PLACES),axis=0)])
    assert (wh>0).all() and len(c)==240*n**3
    for p in range(2*a):
        expected=np.prod(np.arange(7,7+p)/np.arange(11,11+p))
        np.testing.assert_allclose(wh@(F**p),expected,atol=1e-13)
    np.testing.assert_allclose([wh@(F<.5), wh@R, wh@T, wh@(R*T)], [176/1024,2/3,.5,1/3],atol=2e-13)
    return c,np.repeat(wh/len(PLACES),len(PLACES))


def allplaces(w,name):
    c,m=grid(4) if name=="standard4" else splitgrid(int(name[-1]))
    z=0.; total=32768
    for start in range(0,len(c),1024):
        v=c[start:start+1024]
        p,cost=estimate(w,v,0)
        z+=m[start:start+1024]@cond(p,v)
        total+=cost[:,:3].sum()
    return z,total


def outer_models():
    for b,name in enumerate(NETS):
        gen=rng(SHIFT+b)
        for j in range(2):
            z=gen.standard_normal(432)
            for s,sigma in enumerate(SCALES):
                yield b,j,s,read_model(b)+sigma*z


def sanity():
    g=rng(5400096)
    w=read_model(0)+.002*g.normal(size=432)
    fast()
    for n in (4,5):
        c,v=splitgrid(n)
        subset=c[::256].copy()
        p,_=estimate(w,subset,0)
        ref=solve(w,subset,MAIN)[0]
        np.testing.assert_array_equal(p,ref)
        print("chart",n,len(c),"weight sum",v.sum(),"minimum weight",v.min(),"exact forecast replay",len(subset))


def predict():
    start=time.perf_counter()
    fast()
    for idx,(b,j,s,w) in enumerate(outer_models()):
        row=[]
        for name in OUTER_NAMES:
            t=time.perf_counter()
            p,cost=allplaces(w,name)
            row.append((p,cost,time.perf_counter()-t))
        np.savez(path("outer",idx),w=w,results=row)
        print("outer",idx,b,j,s,"elapsed",round(time.perf_counter()-start,2),np.array(row)[:,0])
    print("outer predictions SHA256",digest(np.stack([np.load(path("outer",i))["results"][:,:2] for i in range(24)])))


def measure():
    from az import panel
    info=[]
    for idx,(b,j,s,w) in enumerate(outer_models()):
        data=np.load(path("outer",idx))
        np.testing.assert_array_equal(data["w"],w)
        g=rng(5409600+b,j,s)
        hits=np.zeros(2,int)
        for half in (0,1):
            for _ in range(N//2//32768):
                y,z=panel.choices(w,g.standard_normal((32768,10)))
                hits[half]+=(y==z).sum()
        info.append((*data["results"].T,hits))
        print("outer",NETS[b],j,SCALES[s],"hit halves",*hits,"errors",data["results"][:,0]-hits.sum()/N)
    p,cost,sec,hits=[np.stack(v).reshape(6,2,2,-1) for v in zip(*info)]
    np.savez(CACHE/'outer.npz',p=p,cost=cost,sec=sec,hits=hits)
    ref=hits.sum(-1,keepdims=True)/N
    v=ref*(1-ref)*N/(N-1)
    err=(p-ref)**2-v/N
    iid=v/np.floor(cost/2880)
    boots=rng(5409700).integers(0,2,(20000,6,2))
    row=np.arange(6)[None,:,None]
    draws=err[row,boots].mean((1,2))/iid[row,boots].mean((1,2))
    print("Post-hoc upper-value projection. All placements, s4, same 2 new directions per base. PCG64 5409500+b, references 5409600+b,j,s, bootstrap 5409700.")
    print("scale,rule,bias,corrected RMSE,corrected MSE / iid, descriptive 95% within-base direction interval, mean charge, median seconds.")
    for s,sigma in enumerate(SCALES):
        for k,name in enumerate(OUTER_NAMES):
            ix=(slice(None),slice(None),s,k)
            print(sigma,name,(p-ref)[ix].mean(),np.sqrt(max(0,err[ix].mean())),err[ix].mean()/iid[ix].mean(),
                  *np.quantile(draws[:,s,k],[.025,.975]),cost[ix].mean(),np.median(sec[ix]))


if __name__=="__main__":
    globals()[sys.argv[2]]()
