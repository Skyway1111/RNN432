"""Development only. Separate forecast and reference processes."""
import hashlib
import os
import resource
import sys
import time

import numpy as np
from az import panel
from az.estimators import lattice
from check import models, NAMES
from controls import Original, iid
from fast import DIR, CACHE, CAPS, h, pack, run, all_points

D, N = 128, 2**21
SCALES = np.array([.002,.004])
MATCH = np.load(DIR/'calibration.npz')['matched']
METHODS = ('H','P','P-time','lattice','H64','P64','H-dense','P-dense')
FIELDS = ('estimate','paid','done','spent','rows','setup','nodes','full_active','full_SIMD',
          'pad','dense_done','dense_est','roots','pieces','arcs')
rng = np.random.default_rng


def weights():
    return np.array([w+SCALES[:,None]*rng(5461000+b).standard_normal((D,1,432))
                     for b,w in enumerate(models())]).reshape(-1,2,432)


def shifted(j, seed):
    k=2**j
    u=tuple(rng([seed,int(CAPS[j]),8]).random(10))
    x,y=lattice.inputs(k,k,u)
    lattice.inputs.cache_clear()
    return np.ascontiguousarray(np.vstack([x.numpy().T,y.numpy()]),dtype='f')


def plan(j,seed):
    qs=(*h.layout(CAPS[j],seed),all_points(CAPS[j],seed),all_points(MATCH[j],seed))
    return (qs,tuple(map(pack,qs)),Original(*qs[:3]),shifted(j,seed))


def prices(q,z,raw):
    n=len(raw)
    k=q.grid.idx[:,2]
    count=np.bincount(k,minlength=10)[2:]
    work=17+288*(h.K-1)
    if q.spec is not None:
        work+=h.POINTS*(288*(9-h.K)+204)
    padding=(-count%16)@work
    full_active=q.setup+raw[:,1].sum()
    dense=q.setup+raw[:,2].sum()+padding
    m=np.searchsorted(np.cumsum(raw[:,2]),q.cap-q.setup,side='right')
    # Dense counterfactual, without speculative rows or SIMD padding.
    hit=raw[:m,0]
    value=np.average(1.-(1.-hit)*q.grid.tilt[:m],weights=q.grid.weight[:m])
    assert z[2]>0 and z[1]<=q.cap and z[3]<=z[1] and full_active<=dense
    return [*z,n,q.setup,0 if q.spec is None else len(q.trial),full_active,dense,padding,m,value,
            *raw[:,3:6].sum(0)]


def evaluate(w, plan0):
    qs,(e,l,p,pt),double,x=plan0
    _,z,(u,v)=run(w,e,l,audit=True)
    _,yp,(vp,_)=run(w,p,audit=True)
    _,yt,_=run(w,pt)
    y=np.vstack([z,yp[0]])
    _,ref=double(w)
    qmc=iid(0,w,x.shape[1],np.zeros(32,'u8'),x)[1]/x.shape[1]
    stats=np.array([prices(q,y0,a) for q,y0,a in zip(qs,y,(u,v,vp))])
    mix=lambda a:h.EARLY*a[0]+(1-h.EARLY)*a[1]
    est=[mix(y[:,0]),yp[0,0],yt[0,0],qmc,mix(ref[:,0]),ref[2,0],mix(stats[:,11]),stats[2,11]]
    return np.array(est),stats,ref,yt[0]


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def predict(indices,smoke=False):
    ws=weights()
    if smoke:
        ws=np.array([models()[0]+SCALES[:,None]*rng(5460060).normal(size=432)])
    print("models",NAMES,"weights",ws.shape,digest(ws),"D,N",D,N,"scales",SCALES,"timed P caps",MATCH)
    print("methods",METHODS,"fields",FIELDS,flush=True)
    start=time.process_time()
    pred=[]
    fixed=[plan(j,5460061 if smoke else 5462000) for j in range(4)]
    for i in indices:
        rec=[]
        for f in range(2):
            caps=[]
            for j in range(4):
                layout=fixed[j] if not f else plan(j,5460062 if smoke else 5463000+i)
                caps.append([evaluate(w,layout) for w in ws[i]])
            rec.append(caps)
        pred.append(rec)
        if (i+1)%16==0 or smoke:
            print('through',i,'cpu',round(time.process_time()-start,2),'rss KiB',
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    shape=(len(pred),2,4,2)
    flat=[data for block in pred for row in block for pair in row for data in pair]
    out={}
    for name,items in zip(('est','stats','original','pt'),zip(*flat)):
        z=np.array(items)
        assert np.isfinite(z).all()
        out[name]=z.reshape(*shape,*z.shape[1:])
        print(name,out[name].shape,digest(z))
    return out


def reference(i,s,w,n=N):
    b,j=divmod(i,D)
    gen=rng([5465000+b,j,s])
    counts=np.zeros(2,dtype=np.int64)
    for half in range(2):
        for _ in range(n//(2*65536)):
            x=gen.standard_normal((10,65536)).T
            y,q=panel.choices(w,x)
            counts[half]+=np.count_nonzero(y==q)
    return counts


def truth(indices):
    ws=weights()
    print("models",NAMES,"weights",ws.shape,digest(ws),"N",N)
    t=time.process_time()
    hits=[]
    for i in indices:
        hits.append([reference(i,s,w) for s,w in enumerate(ws[i])])
        if (i+1)%32==0:
            print('through',i,'cpu',round(time.process_time()-t,2),'rss KiB',
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    print("reference",digest(hits))
    return np.array(hits)


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='smoke':
        z=predict([0],True)
        print('P1 smoke max',np.max(abs(z['est'][...,0]-z['est'][...,4])))
        print('synthetic ref count check',reference(0,0,np.zeros(432),2**17))
    elif cmd in ('forecast','truth'):
        chunks=[]
        for b in range(6):
            name=CACHE/f'{cmd}{b}.npz'
            ix=range(b*D,(b+1)*D)
            if not name.exists():
                vals=predict(ix) if cmd=='forecast' else dict(hits=truth(ix))
                np.savez_compressed(name,**vals)
            with np.load(name) as z:
                chunks.append(dict(z))
        result={k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
        np.savez_compressed(DIR/(cmd+'.npz'),**result)
        print("merged",[(k,digest(v)) for k,v in result.items()])
    else:
        raise ValueError(cmd)
