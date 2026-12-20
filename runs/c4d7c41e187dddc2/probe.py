"""Exploratory attribution. Independent histories used only to evaluate projected states."""
from panel import *

LABELS=("first","before_X","at_X","terminal","clipped")
ROWS=256


@lru_cache
def intervention():
    return kernel(ROOT/"probe.cpp","intervene",(P,I,P,P,P,I,P),
                  "-march=native","-mprefer-vector-width=512","-fno-math-errno")


def evaluate(w,c,seed,n=ROWS,check=False):
    assert n%32==0
    z=cuts(c,4)
    target=solve(w,c,MAIN)[0]
    trials=[]
    for half in range(2):
        g=rng(*seed,half)
        counts=np.full((len(c),3),n,np.int32)
        x=inputs(c,counts,g)
        out=np.zeros((len(c),7,3,17))
        intervention()(ptr(w),len(c),ptr(c),ptr(z),ptr(x),n,ptr(out))
        np.testing.assert_allclose(target,out[...,0],atol=1e-12,rtol=0.)
        p=np.zeros_like(target)
        LIB.simulate(ptr(w),len(c),ptr(c),ptr(x),counts.ctypes.data,ptr(p),None)
        np.testing.assert_equal(p,out[...,1])
        if check:
            # Earliest time has zero latent variables if the first input is fixed.
            first=np.minimum(free_slots(c),c[:,:2].min(1)[:,None])
            np.testing.assert_equal(out[...,7][first==0],np.zeros_like(out[...,7][first==0]))
            np.testing.assert_equal(out[...,9][c[:,2]==9],out[...,10][c[:,2]==9])
        trials.append((out*masses(c)[...,None]).sum((1,2)))
    return np.stack(trials)


def draw():
    for b in range(len(NETS)):
        gen=rng(5408400+b)
        for j in range(6):
            w=read_model(b)
            d=gen.standard_normal(432)
            c=contexts(rng(5408500+b,j),64)
            for s in range(2):
                yield w+SCALES[s]*d,c,(5408600+b,j,s)


def report(v):
    # paired event probabilities after each substitution. All corrections cross independent halves.
    e=v[...,2:7]-v[...,1:2]
    delta=v[...,0]-v[...,1]
    r=v[...,0:1]-v[...,2:7]
    total=(delta[...,0,:]*delta[...,1,:]).mean(-1)
    def cross(z):
        return (z[...,0,:,:]*z[...,1,:,:]).mean(-2)
    # total discrepancy = (projection gate/state effect) + (remaining difference).
    return np.concatenate([total[...,None],cross(e),cross(r),
                           v[...,7:12].mean((-3,-2)),v[...,12:17].mean((-3,-2))],-1)


def probe_all():
    t=time.perf_counter()
    raw=[]
    for k,(w,c,seed) in enumerate(draw()):
        z=np.concatenate([evaluate(w,x,(*seed,i),check=True) for i,x in enumerate(np.array_split(c,4))],1)
        raw.append(z)
        if (k+1)%12==0:
            print("probe",k+1,"wall",round(time.perf_counter()-t,3))
    raw=np.stack(raw).reshape(6,6,2,2,64,17)
    np.savez_compressed(CACHE/'probe.npz',probe=raw)
    print("State substitutions, fresh 6 directions per base, 64 contexts, 21x256 draws per half. Seeds PCG64 5408400..5408605.")
    print("Replace h_t from actual input latent coefficients, then evaluate true suffix, no estimator calibration.")
    print("Columns: checkpoint, p_state-vs-true MSE / p_shadow-vs-true MSE, pointwise 95%; remaining MSE ratio, cross ratio, decision disagreement, negative coordinate rate.")
    metrics=report(raw)
    gen=rng(5408700)
    ix=gen.integers(0,6,size=(20000,6,6))
    for s in range(2):
        avg=metrics[:,:,s].mean((0,1))
        draws=metrics[np.arange(6)[None,:,None],ix,s].mean((1,2))
        print("sigma",SCALES[s],"total corrected MSE",avg[0])
        for k,label in enumerate(LABELS):
            a=avg[1+k]/avg[0]
            b=avg[6+k]/avg[0]
            print(label,a,*np.quantile(draws[:,1+k]/draws[:,0],[.025,.975]),
                  b,1-a-b,avg[11+k],avg[16+k])
    print("Selected failure recheck, PCG64 5408800; one direction of s2, context 11.")
    for i,(b,j,s,w,c) in enumerate(models()):
        if (b,j)!=(3,8): continue
        v=evaluate(w,c[11:12],(5408800,s),n=8192,check=True)
        print(SCALES[s],"projected, true, substitutions",v[:,:,:7].mean((0,1)))
        print(SCALES[s],"disagreement and negative fractions",v[:,:,7:].mean((0,1)))


def preflight():
    gen=rng(5400097)
    w=read_model(0)+.002*gen.normal(size=432)
    c=contexts(gen,8)
    z=evaluate(w,c,(5400098,),n=64,check=True)
    print("substitution check",z.shape,report(z),"native truth and early/equal-time controls passed")


if __name__=="__main__":
    (preflight if sys.argv[1]=="probecheck" else probe_all)()
