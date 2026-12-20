"""Toy-motivated exploratory X sign knot. Only the negative-U base planes change."""
from experiment import *
from nulls import signed_cuts

def moved(w,c):
    c=np.ascontiguousarray(c)
    z=signed_cuts(c)
    p=np.zeros((len(c),240,7,3))
    work=np.zeros((len(c),4))
    FAST.shared(ptr(w),len(c),ptr(c),ptr(z),ptr(p),ptr(work))
    assert np.isfinite(p).all() and p.min()>=-1e-8 and p.max()<=1+1e-8
    return p,work

def pilot():
    c,x,names,q=rules()
    w=read_model(1)+.004*rng(5540040).normal(size=432)
    c=c[(q[0]>0)&(x[:,0]<.5)][:4]
    p,u=moved(w,c)
    pp,v=forecast(w,c)
    band=np.stack([c[:,5:2:-1],np.column_stack([c[:,4:2:-1],np.full(len(c),9.)])])
    change=(band[0]<0)&(band[1]>0)
    delta=abs(p-pp).max((1,2))
    print('sign pilot per-band maximum',delta)
    np.testing.assert_allclose(delta[~change],0,atol=1e-11,rtol=0)

def run():
    c,x,names,q=rules()
    ids=np.flatnonzero((q[0]>0)&(x[:,0]<.5))
    start=time.process_time()
    preds=[]
    costs=[]
    for i,(b,j,s,w) in enumerate(cases()):
        p,m=moved(w,c[ids])
        preds.append(p.mean((1,2)))
        costs.append(m)
        print('sign',i,'CPU',time.process_time()-start)
    np.savez(TMP/'signed.npz',preds=preds,costs=costs,ids=ids)
    print('sign forecasts',fingerprint(preds,costs,ids))

if __name__=='__main__': globals()[sys.argv[1]]()
