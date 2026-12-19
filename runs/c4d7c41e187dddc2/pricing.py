"""Supplementary separate paired noise panel. Compare the shared projection, sparse iid and warmed timings."""
from reuse import *
import scipy

JOBS=16
NC=80
HALF_DRAWS=192
NAMES=("cost","shadow","rank","point","live","iid","sparse","fresh","packed","stratified",
       "gate","gate_iid","gate_sparse","frozen","mse_raw","bias","ops_active","trunc_live",
       "seconds_reuse","seconds_fresh","seconds_packed","cost_point","cost_live")


def rows(check=False):
    for b in range(1 if check else 6):
        gen=rng(5400094 if check else 5409000+b)
        for j in range(1 if check else JOBS):
            d=gen.standard_normal(432)
            c=contexts(rng(5400095 if check else 5409100+b,j),8 if check else NC)
            for s in (0,1):
                yield b,j,s,read_model(b)+SCALES[s]*d,c


def warm(w,c,gen):
    sizes=np.full((len(c),3),32,np.int32)
    p=np.zeros((len(c),7,3))
    x=inputs(c,sizes,gen)
    def packed(x):
        LIB.simulate(ptr(w),len(c),ptr(c),ptr(x),sizes.ctypes.data,ptr(p),None)
        return cond(p,c)
    def timeit(fn):
        start=time.perf_counter()
        fn()
        return (time.perf_counter()-start)/len(c)
    times=[]
    for _ in range(3):
        times.append([timeit(lambda:cond(estimate(w,c,0)[0],c)),
                      timeit(lambda:packed(inputs(c,sizes,gen))),timeit(lambda:packed(x))])
    return np.median(times,axis=0)


def prepare(b,j,s,w,c,check=False):
    g=rng(5400094 if check else 5409200+b,j,s)
    p,work=estimate(w,c,0)
    cap=work[:,:3].sum(1).astype(int)
    other,act,dense=solve(w,c,MAIN)
    np.testing.assert_array_equal(p,other)
    rank=solve(w,c,"rank")[0]
    pt,used=point(w,c,cap,g)
    live_p,live_spent,cut=live(w,c,cap,g)
    assert (live_spent<=cap).all() and (used<=cap).all()
    return dict(w=w,c=c,p=p,rank=rank,pt=pt,line=live_p,act=act,dense=dense[:,:3].sum(1)+1024,cap=cap,
                timing=warm(w,c,g),point_spent=used,line_spent=live_spent,trunc=cut)


def score_one(f,key):
    w,c,p=f["w"],f["c"],f["p"]
    ref,gate=[],[]
    for half in (0,1):
        g=rng(*key,half)
        parts=[sample(w,block,HALF_DRAWS,g) for block in np.array_split(c,max(1,len(c)//10))]
        r,a=[np.concatenate(items) for items in zip(*parts)]
        ref.append(r)
        gate.append(a)
    y,z=[cond(r,c) for r in ref]
    r1,r2=ref
    h1,h2=gate
    var=(y+z)/2-y*z
    gate_var=((h1+h2)/2-h1*h2).mean(1)
    # Input multiplies, gate scans, active columns in all nine recurrences and readout.
    occ=((h1+h2)/2).reshape(-1,10,16).sum(2)
    active=320+16*occ[:,:9].sum(1)+10*occ[:,9]
    cap=f["cap"]
    def error(v):
        a=cond(v,c)
        return (a-y)*(a-z)
    def mse(cost): return var/np.floor(cap/cost)
    t,a,b=f["timing"]
    fresh=var/np.floor(21*32*t/a)
    packed=var/np.floor(21*32*t/b)
    within=((r1+r2)/2-r1*r2)
    strat=(masses(c)**2*within).sum((1,2))/np.floor(cap/(21*2880))
    gate_mse=((f["act"]-h1)*(f["act"]-h2)).mean(1)
    bias=cond(p,c)-(y+z)/2
    results=[cap,error(p),error(f["rank"]),error(f["pt"]),error(f["line"]),mse(2880),mse(active),
             fresh,packed,strat,gate_mse,gate_var/np.floor(f["dense"]/2880),gate_var/np.floor(f["dense"]/active),
             var/np.floor(f["dense"]/2880),bias**2,bias,active,f["trunc"]<0,t,a,b,f["point_spent"],f["line_spent"]]
    return np.array([np.mean(v) for v in results])


def check():
    for b,j,s,w,c in rows(True):
        f=prepare(b,j,s,w,c,True)
        result=score_one(f,(5400096,s))
        assert len(result)==len(NAMES) and np.isfinite(result).all()
        print("new-panel smoke",s,fmt(result))


def forecast():
    h=hashlib.sha256()
    start=time.perf_counter()
    for i,args in enumerate(rows()):
        f=prepare(*args)
        np.savez(path("pricing",i),**f)
        for k,v in f.items():
            if k!="timing": h.update(v.tobytes())
        if (i+1)%32==0: print("supplement forecasts",i+1,time.perf_counter()-start,h.hexdigest())


def validate():
    stats=[]
    start=time.perf_counter()
    for i,(b,j,s,w,c) in enumerate(rows()):
        with np.load(path("pricing",i)) as f:
            a=dict(f)
        np.testing.assert_equal(w,a["w"])
        np.testing.assert_equal(c,a["c"])
        stats.append(score_one(a,(5409300+b,j,s)))
        if (i+1)%32==0: print("supplement truth",i+1,time.perf_counter()-start)
    x=np.stack(stats).reshape(6,JOBS,2,len(NAMES))
    np.savez_compressed(CACHE/"pricing.npz",stats=x,terms=NAMES)
    print("Independent confirmation. PCG64 5409000+b W, 5409100+b,j contexts, 5409200+b,j,s control and clocks, 5409300+b,j,s,half truth, bootstrap 5409400.")
    print("80 contexts, 16 paired directions per base. Timing warmed model-batch throughput over 80 contexts. Fresh and packed use ideal iid at measured FP64 throughput; match draws in balanced cell batches of 32; fresh includes PCG64 and ndtri.")
    print("Environment",np.__version__,scipy.__version__)
    print("means",*NAMES)
    for s,sigma in enumerate(SCALES):
        print(sigma,fmt(x[:,:,s].mean((0,1))))
    g=rng(5409400)
    freq=g.multinomial(JOBS,np.full(JOBS,1/JOBS),size=(NBOOT,6))
    draws=(freq.reshape(NBOOT,-1)@x.reshape(6*JOBS,-1)).reshape(NBOOT,2,len(NAMES))/(6*JOBS)
    raw=np.concatenate([x.mean((0,1))[None],draws])
    def get(name): return raw[...,NAMES.index(name)].T
    ratios={f"shadow/{name}":get("shadow")/get(name) for name in
            ("rank","point","live","iid","sparse","fresh","packed","stratified","frozen")}
    ratios.update({f"gate/{name}":get("gate")/get(name) for name in ("gate_iid","gate_sparse")})
    limits=bands(np.stack(list(ratios.values())))
    print("point ratio, percentile 95, joint 95. Gate estimates charged at original frozen density.")
    for s,sigma in enumerate(SCALES):
        for i,label in enumerate(ratios):
            print(sigma,label,fmt(limits[i,s]))
        for b,base in enumerate(NETS):
            row=x[b,:,s].mean(0)
            print("base",sigma,base,"MSE/iid,sparse,fresh,packed,live",fmt(row[1]/row[[5,6,7,8,4]]))


if __name__=="__main__":
    globals()[sys.argv[2]]()
