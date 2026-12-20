"""Exploratory recovery of missing lower-noise nodes after the primary score."""
from pack import *

def groups():
    with np.load(TMP/'lock.npz') as z:
        q,names,c=z['q'],list(z['names']),z['c']
    have=q[4]!=0
    extra=np.any([q[names.index(k)]!=0 for k in ('compact','swap','opposite')],0)&~have
    rest=(q[3]!=0)&~(have|extra)
    a,b=map(np.flatnonzero,(extra,rest))
    assert (len(a),len(b))==(54,71)
    return c,(a,b)

def predict_more(group):
    c,parts=groups()
    for i,(b,j,s,w) in enumerate(cases()):
        if s==0: predict(30+group*6+b,w,c,parts[group])

def read_extra(w,b,c,parts):
    p,mac,t=zip(*[load_prediction(30+j*6+b,w,idx) for j,idx in enumerate(parts)])
    return tuple(map(np.concatenate,(p,mac,t)))

def lock_extra(n):
    c,parts=groups()
    parts=parts[:n]
    ids=np.concatenate(parts)
    hashes=[]
    for b,j,s,w in cases():
        if s: continue
        p,mac,_=read_extra(w,b,c,parts)
        hashes.append(fingerprint(w,c[ids],p,mac))
    print('Additional .002 knots',len(ids),'forecast hashes',*hashes,'combined',fingerprint(np.array(hashes)))
    np.savez(TMP/'extended_lock.npz',ids=ids,hashes=hashes,n=n)

def validate_extra():
    c,parts=groups()
    with np.load(TMP/'extended_lock.npz') as z:
        ids,hashes,n=z['ids'],z['hashes'],int(z['n'])
    np.testing.assert_array_equal(ids,np.concatenate(parts[:n]))
    m=-np.diff(edges(c[ids]))/ndtr(-c[ids,5,None])
    data=[]
    for b,j,s,w in cases():
        if s: continue
        p,work,wall=read_extra(w,b,c,parts[:n])
        assert fingerprint(w,c[ids],p,work)==hashes[b]
        h=np.stack([physical(w,c[ids],DRAWS,rng(5546100+b,j,s,t)) for t in range(2)]).astype(np.uint8)
        d=compress(p,h,m)
        d.update(work=work,wall=wall,raw_hash=fingerprint(h))
        data.append(d)
        print('extra physical',NETS[b],d['raw_hash'])
    table={k:np.stack([d[k] for d in data]) for k in data[0]}
    np.savez_compressed(TMP/'extra.npz',**table,hashes=hashes,ids=ids,mass=m)

def expand(folder):
    with np.load(folder/'measurements.npz') as z: c,x,q,names=z['c'],z['x'],z['q'],z['names']
    with np.load(folder/'lower.npz') as z: low=dict(z)
    with np.load(folder/'extra.npz') as z: extra=dict(z)
    ids=np.r_[ids_for(6*J,q),extra['ids']]
    order=ids.argsort()
    assert len(np.unique(ids))==len(ids)
    valid=(q[:,~np.isin(np.arange(len(c)),ids)]==0).all(1)
    for key in ['by_k','work','wall','conditional','cell','bern','counts','mass']:
        axis=2 if key=='counts' else 0 if key=='mass' else 1
        low[key]=np.take(np.concatenate([low[key],extra[key]],axis),order,axis)
    sub=ids[order]
    low.update(c=c[sub],x=x[sub],q=q[valid][:,sub],names=names[valid])
    return low

def report(mode=0):
    from score import measures,summary,continuous,detail,fmt
    low=expand(TMP if mode else HERE)
    a=measures(low)
    names=list(low['names'])
    print('Exploratory union of',len(low['c']),'.002 nodes after main results, before inspecting any lower outcomes. Original lower panel unchanged.')
    if 'RT' in names:
        summary(a,names,low,slice(None))
        continuous(a,low,slice(None))
        detail(a,low)
    print('Rule, baseline-relative pure outer MSE, projection MSE, signed cross change, total MSE ratio, work-risk ratio')
    for j,name in enumerate(names):
        o,d,m,t,k=[a[v].mean(0) for v in ('o','d','mix','total','work')]
        print(name,fmt([o[j]/o[0],d[j]/d[0],m[j]-m[0],t[j]/t[0],t[j]*k[j]/(t[0]*k[0])]))

if __name__=='__main__': globals()[sys.argv[1]](*map(int,sys.argv[2:]))
