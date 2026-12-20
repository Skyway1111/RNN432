"""A substantially cheaper whole-model control, separate from matching conditional caps."""
from integrated import *
from az.estimators import refine

BUDGETS=(7_200_000,57_600_000,460_800_000)
def run(w,key):
    out=[]
    for cap in BUDGETS:
        weights=(w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16))
        start=time.perf_counter()
        value,charge,details=refine.solve(weights,cap,seed=key)
        assert charge<=cap and np.isfinite(value)
        out.append([value,charge,*details[:2],time.perf_counter()-start])
        refine.grid.cache_clear()
    return np.array(out)

def predict(quick=False):
    if quick:
        w=read_model(0)+.002*rng(5450660).normal(size=432)
        print('full live pilot',run(w,(5450661,)))
        return
    start=time.perf_counter()
    a=np.stack([run(w,(5457400+b,j,s)) for b,j,s,w in copies()]).reshape(6,REP,2,3,-1)
    np.save(TMP/'live.npy',a)
    print('whole control PCG64 5457400+b,j,s, before validation, elapsed',round(time.perf_counter()-start,3),'SHA256 excluding clocks',digest(a[...,:4]))

def score(path=TMP):
    z=np.load(path/'live.npy')
    t=np.load(path/'integrated.npz')['values']
    p=z[...,0]
    y=t[...,8:10]/(FULL//2)
    risk=(p[...,None]-y[...,None,:]).prod(-1)
    var=y.mean(-1)-y.prod(-1)
    pair=(t[...,1,None]-y).prod(-1)
    print('Whole live refine.solve on fresh development layouts. Descriptive, cap MAC, spent, interruptions, MSE, MSE/dense at cap, mean absolute error vs noisy direct reference, pair MSE - live MSE, mean seconds.')
    for s,sigma in enumerate(SCALES):
        for j,cap in enumerate(BUDGETS):
            r=risk[:,:,s,j].mean()
            d=z[:,:,s,j]
            print(sigma,cap,fmt([d[...,1].mean(),np.sum(d[...,2]!=d[...,3]),r,r/(var[:,:,s].mean()/(cap//2880)),
                                  np.mean(abs(d[...,0]-y[:,:,s].mean(-1))),pair[:,:,s].mean()-r,d[...,-1].mean()]))

if __name__=='__main__':
    if sys.argv[1]=='score': score()
    else: predict(sys.argv[1]=='smoke')
