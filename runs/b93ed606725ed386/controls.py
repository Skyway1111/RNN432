"""Independent cheaper competitors and an estimate of ideal continuous projection bias."""
from additional import *
from scipy.stats import qmc
from az.estimators import refine
from study import sample, independent

NCTX=4096
PER=32
CAPS=(57_600_000,460_800_000)
POWER=18

def cheap(w,key):
    res=[]
    wt=(w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16))
    for cap in CAPS:
        start=time.perf_counter()
        p,c,detail=refine.solve(wt,cap,seed=key)
        assert c<=cap and np.isfinite(p)
        res.append([p,c,*detail[:2],time.perf_counter()-start])
        refine.grid.cache_clear()
    start=time.perf_counter()
    g=qmc.Sobol(10,bits=52,rng=rng(*key,1))
    x=g.random_base2(POWER)
    np.clip(x,2.**-53,1.-2.**-53,out=x)
    ndtri(x,out=x)
    p,y=classify(w,x.T.copy())
    res.append([(p==y).mean(),2880*len(y),len(y),len(y),time.perf_counter()-start])
    return np.array(res)

def projected(w,g,n):
    c=contexts(g,n)
    p,work=individual(w,c)
    return c,cond(p,c),work[:,:3].sum(1)

def rate(w,c,g):
    out=[]
    for u in np.array_split(c,len(c)//64):
        r,_=sample(w,u,PER,g,gates=False)
        out.append(cond(r,u))
    return np.concatenate(out)

def pilot():
    w=read_model(3)+.004*rng(5540020).normal(size=432)
    print('cheaper controls',cheap(w,(5540021,)))
    start=time.process_time()
    c,u,k=projected(w,rng(5540022),128)
    print('128 projected',time.process_time()-start,u.mean(),k.mean())
    start=time.process_time()
    y=rate(w,c,rng(5540023))
    print('128 reference',time.process_time()-start,y.mean())
    r,g,x=sample(w,c[:8],PER,rng(5540024),return_x=True)
    z,v=independent(w,c[:8],np.full((8,3),PER),x)
    np.testing.assert_array_equal(r,z)
    np.testing.assert_allclose(g,v,atol=1e-13)
    print('independent contexts',8*PER*21,'decisions passed')

def predict_controls(first,last):
    for i,(b,j,s,w) in enumerate(cases()):
        if not first<=i<last: continue
        t=time.process_time()
        value=cheap(w,(5545000+b,j,s))
        c,p,work=projected(w,rng(5544000+b,j,s),NCTX)
        np.savez(loc('controls',i),value=value,c=c,p=p,work=work)
        print('controls',i,'CPU',time.process_time()-t,fingerprint(value[:,:4],c,p,work))

def truth_controls(first,last):
    for i,(b,j,s,w) in enumerate(cases()):
        if not first<=i<last: continue
        start=time.process_time()
        with np.load(loc('controls',i)) as z:
            c=z['c']
        np.testing.assert_array_equal(c,contexts(rng(5544000+b,j,s),NCTX))
        y=np.stack([rate(w,c,rng(5544100+b,j,s,t)) for t in range(2)])
        np.savez(loc('ctruth',i),y=y)
        print('control reference',i,'CPU',time.process_time()-start,fingerprint(y))

if __name__=='__main__': globals()[sys.argv[1]](*map(int,sys.argv[2:]))
