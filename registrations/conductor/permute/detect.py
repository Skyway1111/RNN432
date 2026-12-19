"""Post-acquisition measurements. Uses no training inputs."""
import sys
from time import process_time
import numpy as np
from az.native import kernel, F64,INT
from az import panel
from cube import out,readouts,choose,read,design
from collect import N,levels,taps,read0,digest,arms,path,xp,predictions

def detect(w,x):
    assert len(x)%32==0 and w.shape[-1]==432
    a=np.empty((*w.shape[:-1],16))
    run=kernel(__file__,'detect',(INT,INT,F64,F64,F64),'-march=native','-mprefer-vector-width=512','-fopenmp-simd')
    run(w.size//432,len(x),np.ascontiguousarray(w,float),np.ascontiguousarray(x.T),a)
    return a

def measure(i,k,d,o):
    ok=bool(d['valid'])
    base=dict(q=d['q'],valid=ok,extra=d['extra'])
    if not ok:
        z=np.full((4,38),-1)
        return dict(**base,top=z,alt=z,accuracy=z*0.,fail=z<0,pred=np.repeat(z[...,None],8,-1),marg=np.zeros_like(z,float),lst=np.zeros((4,38,16)))
    assert digest(d)==o['source']
    s=arms(d['c'],d['q'],int(d['extra']))
    w=np.r_[s[None,:,0],o['w'].astype(float)]
    fail=(~np.isfinite(w)).any(-1)
    assert not np.any(fail) or o['count']>0
    w[fail]=0.
    def get(m,j=2048):return np.random.default_rng([m,i,k]).normal(size=(j,10))
    z=detect(w,get(885402));a=detect(w,get(885403))
    def best(x):
        return np.where(np.isfinite(x.min(-1)),x.argmin(-1),-1)
    lbl,second=panel.choices(w,get(885404,8192))
    accuracy=np.where(fail,0.,(lbl==second).mean(-1))
    pred=np.concatenate([d['init'][None],d['pred']])
    with np.errstate(invalid='ignore'):
        z2=np.partition(z,1,axis=-1)
        marg=z2[:,:,1]-z2[:,:,0]
    return dict(**base,top=best(z),alt=best(a),accuracy=accuracy,fail=fail,pred=pred,marg=marg,lst=z)

def smoke():
    st=read(865005,4096);q=choose(st,xp)
    w=arms(st,q,4)[:,0]
    x=np.random.default_rng(884867).normal(size=(2048,10))
    a=detect(w,x)
    b=-np.stack([readouts(p,x)[1] for p in w])
    np.testing.assert_allclose(a,b,rtol=1e-11,atol=1.e-12)
    np.testing.assert_allclose(a[32,design(q)[-1][:16]],a[0],atol=1.e-12)
    print('detector exact winner',sum(a.argmin(-1)==b.argmin(-1)),'of',len(a))
    t=process_time()
    d=predictions(st,1,4,[4,8,12])
    y=measure(2000,1,d,dict(w=d['pre'],source=digest(d),count=0))
    print('sec per cut',round(process_time()-t,3))
    print({k:v.shape for k,v in y.items() if k!='valid' and hasattr(v,'shape')})

def gather(start=0,stop=N):
    assert all(path(i,k,s).exists() for i in range(N) for k in range(3) for s in ('pre','post'))
    te=process_time()
    for i in range(start,stop):
        dest=out/'cases'/f'{i}_assay.npz'
        if dest.exists():continue
        z=[measure(i,k,read0(i,k,'pre'),read0(i,k,'post')) for k in range(3)]
        np.savez_compressed(dest,**{k:np.stack([m[k] for m in z]) for k in z[0]})
        if i%8==7:print('assay',i,process_time()-te,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    elif sys.argv[1]=='held':gather()
