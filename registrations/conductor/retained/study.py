"""Registration and immutable forecasts for a test of training-mediated transmission."""
from measure import *
from hashlib import sha256
from functools import lru_cache
TEST=ROOT/'test'
DIMS=[(2,2),(4,3),(16,3),(4,10),(16,10)]
KEYS=range(3450000,3450096)
AGE=4096
TAPS=STOPS[3:]
def alljobs():
    return [(s,d,n) for s in KEYS for d,n in DIMS]
def name(phase,s,d,n):return TEST/f'{phase}_{d}_{n}_{s}.npz'
def lock(phase):
    h=sha256()
    for seed,d,n in alljobs():
        h.update(name(phase,seed,d,n).read_bytes())
    return h.hexdigest()
def freeze(s,d,n):
    w=zoo.flat(zoo.initialize(s,(d,n)))
    state=b.begin(w,s,d,n,[AGE])[0]
    data=design(state,s,d,n)
    v=data['edit']
    np.testing.assert_allclose(np.linalg.norm(v,axis=1),1.,rtol=1.e-10)
    assert np.max(abs(v[4:6]@data['rank'].T))<1.e-8
    assert np.max(abs(v[4:6,data['site']]))<1.e-8
    return data
def replay(f):
    s,d,n=map(int,(f['seed'],f['d'],f['n']))
    e=int(f['site'])
    delta=f['edit']
    base=f['start']
    q=np.broadcast_to(base,(8,2,*base.shape)).copy()
    q[:,0,0]+=EPS*delta
    q[:,1,0]-=EPS*delta
    rng=np.random.default_rng([3459003,s,d,n])
    orig=[q.copy()]
    branches=[]
    for t in range(STOPS[-1]):
        x,y=b.batch(rng,n)
        for state in q.reshape(-1,3,len(base[0])):
            g=b.standard(field.unpack(state[0],d,n),x,y)
            b.step(state,g,t+AGE,d)
        if t+1 not in STOPS:continue
        orig.append(q[:8].copy())
        if t+1==16:
            edited=q[4:6]
            mean=edited.mean(1,keepdims=True)
            # Pool the entire target state across the pair, or its exact complement.
            r=edited.copy()
            r[:,:,:,e]=mean[:,:,:,e]
            p=np.broadcast_to(mean,r.shape).copy()
            p[:,:,:,e]=edited[:,:,:,e]
            q=np.concatenate([q,r,p])
        if t+1>=16:branches.append(q[8:].copy())
    obs,other=np.stack(orig),np.stack(branches)
    assert np.isfinite(obs).all() and np.isfinite(other).all()
    return dict(obs=obs,other=other,func=function(obs,s,d,n),seed=s)
def trial(mode,j=0,k=1):
    assert mode in ['f','o']
    work=alljobs()
    if mode=='o':assert lock('f')==(TEST/'lock').read_text().strip()
    t=process_time()
    for i in range(j,len(work),k):
        s,d,n=work[i]
        p=name(mode,s,d,n)
        if p.exists():continue
        if mode=='f':
            data=freeze(s,d,n)
        else:
            data=replay(dict(np.load(name('f',s,d,n))))
        tmp=p.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**data)
        tmp.replace(p)
        print('done',mode,s,d,n,round(process_time()-t,2),flush=True)
def check(s,d,n):
    t=process_time()
    z=freeze(s,d,n)
    a=replay(z)
    q=a['obs']
    f=DEV/f'{d}_{n}_{s}.npz'
    if f.exists():
        old=dict(np.load(f))
        np.testing.assert_array_equal(q,old['obs'])
    u=a['other']
    idx=z['site']
    direct=u[0,:2,:,:,idx]
    np.testing.assert_array_equal(direct[:,0],direct[:,1])
    keep=u[0,2:,0]-u[0,2:,1];keep[:,:,idx]=0.
    assert np.max(abs(keep))==0.
    print('smoke',s,d,n,'seconds',process_time()-t,'initial norm',np.linalg.norm(z['edit'],axis=1),'q',q.shape,flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='smoke':
        for d,n in DIMS:check(2304000,d,n)
    elif mode=='seal':
        v=lock('f')
        (TEST/'lock').write_text(v)
        print(v)
    else:trial(mode,*map(int,sys.argv[2:]))
