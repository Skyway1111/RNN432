"""Joint placements for a given A,B,U. Verify every cell against ordinary forecasts."""
from integrated import *

LIBSH=ct.CDLL(str(TMP/'shared.so'))
LIBSH.shared.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p]
LIBSH.shared.restype=None

def all_at_once(w,c):
    c=np.ascontiguousarray(c)
    z=design(c,4,2,'near')
    p=np.zeros((len(c),240,7,3))
    charge=np.zeros((len(c),4))
    LIBSH.shared(ptr(w),len(c),ptr(c),ptr(z),ptr(p),ptr(charge))
    assert np.isfinite(p).all() and p.min()>-1e-8 and p.max()<1+1e-7
    return p,charge

def smoke():
    g=rng(5450700)
    c=np.array([[0,1,2,1.3,.6,.4],[0,1,2,1.,.1,-.24]])
    w=read_model(0)+.002*g.normal(size=432)
    check(w,c)

def check(w,c):
    t=time.perf_counter()
    p,work=all_at_once(w,c)
    t1=time.perf_counter()
    old=np.column_stack([np.tile(PLACES,(len(c),1)),np.repeat(c[:,3:],240,0)])
    p0,v=estimate(w,old,*PRIMARY)
    delta=abs(p.reshape(-1,7,3)-p0)
    print("shared",len(c),p.size,"cells, max difference",delta.max(),"MAC ratio",work[:,:3].sum()/v[:,:3].sum(),"seconds",t1-t,time.perf_counter()-t1)
    np.testing.assert_allclose(p.reshape(-1,7,3),p0,atol=1e-8,rtol=0)

def price():
    rows=[]
    start=time.perf_counter()
    for i,(b,j,s,w,_) in enumerate(cases()):
        c=contexts(rng(5458000+b,j),4)
        if j==0: check(w,c[:1])
        _,work=all_at_once(w,c)
        rows.append(work[:,:3].sum(1))
        if (i+1)%36==0: print('pricing',i+1,'elapsed',time.perf_counter()-start)
    a=np.stack(rows).reshape(6,DIRECTIONS,2,-1)
    np.save(TMP/'prices.npy',a)
    report_prices(a)

def report_prices(a):
    z=np.load(TMP/'summary.npz')
    v=z['metrics'][...,0]
    q=z['tab'][...,MAIN,:]
    info=np.stack([a.mean(-1),v,q[...,3],q[...,4]],-1)
    sampled=sample_means(info,weights())
    cost,var,bias,original=np.moveaxis(sampled,-1,0)
    ratio=limits(np.stack([cost/(240*original),cost*bias/(2880*var)],-1))
    print('Exploratory shared-prefix pricing. Independent PCG64 5458000+b,j A,B,U quartets, all 240 placements, same main models.')
    print('scale charge, ratio to 240 unshared mean costs [percentile lower/upper, joint lower/upper], ideal bias^2 vs dense iid at that charge [same intervals].')
    for s,sigma in enumerate(SCALES): print(sigma,cost[0,s],fmt(ratio[s]))

def grid_price():
    c,m=splitgrid(LEVEL)
    out=[]
    start=time.perf_counter()
    for i,(b,j,s,w) in enumerate(copies()):
        p,cost=all_at_once(w,c[::240])
        values=cond(p.reshape(-1,7,3),c)
        y=values@m
        with np.load(loc('integrated',i)) as z:
            v,old,wall=z['table'][1]
        discrepancy=abs(v-y)
        assert discrepancy<1e-9
        charge=32768+cost[:,:3].sum()
        out.append([y,charge,v,old,discrepancy])
        print('shared whole',i+1,NETS[b],j,s,fmt(out[-1]),'elapsed',round(time.perf_counter()-start,1))
    a=np.stack(out).reshape(6,REP,2,-1)
    np.save(TMP/'shared_grid.npy',a)
    print('post hoc shared grid whole maximum abs error, work ratio',a[...,4].max(),a[...,1].mean()/a[...,3].mean())

if __name__=='__main__': globals()[sys.argv[1]]()
