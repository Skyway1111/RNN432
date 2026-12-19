"""Two independently adapting readouts. Blind forecast before each future is computed."""
from components import *
from hashlib import sha256
SEEDS=range(3460000,3460096)
TASKS=[(s,a) for s in SEEDS for a in AGE]
def path(mode,s,a):return HELD/f'{mode}_{s}_{a}.npz'
def lock(m='f'):
    h=sha256()
    for s,a in TASKS:h.update(path(m,s,a).read_bytes())
    return h.hexdigest()
def prepare(s):
    w=zoo.flat(zoo.initialize(s,(16,10)))
    return b.begin(w,s,16,10,AGE)
def probe(s,age):return np.random.default_rng([3469011,s,age]).normal(size=(2048,10))
def extra(d,x):
    o=ARMS.index('O')
    w=join(d['cut'][:,o,:,:272],d['second'])
    labels,true=panel.choices(w[:,0],x)
    return (labels==true).mean(-1)
def predict(s,age,u):
    q=choose(u,np.random.default_rng(3469010).normal(size=(1024,10)))
    assert np.min(u[0,q])>0
    x=probe(s,age)
    pred=[]
    for k in (4,2,1):
        d=pulse(u,s,age,q,k)
        obs,ac=measure(d['cut'],u,q,x)
        pred.append((d['cut'][:,:,0],obs,ac,extra(d,x)))
    W,pred,fac,ko=map(np.stack,zip(*pred))
    return dict(u=u,q=q,seed=s,age=age,W=W,pred=pred,fac=fac,ko=ko)
def follow(d,s,a):
    rng=np.random.default_rng([3469003,s,a])
    u,q=d['u'],d['q']
    z=pulse(u,s,a,q)
    x=probe(s,a)
    late=a==8192
    end=reunion(z,(128,256))
    if late:
        for _ in range(192):b.batch(rng,10)
        tail=end[-1,[0,ARMS.index('O'),-2,-1]].copy()
        for t in range(256,1024):
            inputs,y=b.batch(rng,10)
            for r in tail:b.step(r,b.standard(field.unpack(r[0],16,10),inputs,y),a+t,16)
        more,ta=measure(tail,u,q,x)
    else:tail,more,ta=(),(),()
    obs,ac=measure(z['cut'],u,q,x)
    post,rc=measure(end,u,q,x)
    assert np.isfinite(end).all() and np.isfinite(tail).all()
    return dict(**z,obs=obs,ac=ac,acc1=extra(z,x),end=end,post=post,rc=rc,tail=tail,more=more,ta=ta)
def run(m,i=0,n=1):
    if m=='lock':print(lock());return
    assert m in ['f','o']
    if m=='o':assert lock()==(HELD/'lock').read_text().strip()
    t=process_time()
    for s in list(SEEDS)[i::n]:
        if all(path(m,s,a).exists() for a in AGE):continue
        if m=='f':P=prepare(s)
        for j,a in enumerate(AGE):
            dest=path(m,s,a)
            if dest.exists():continue
            z=predict(s,a,P[j]) if m=='f' else follow(dict(np.load(path('f',s,a))),s,a)
            tmp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**z)
            tmp.replace(dest)
            print(m,s,a,round(process_time()-t,2),flush=True)
def check(s,a):
    t=process_time()
    u=read(s,a)
    f=predict(s,a,u)
    obs=follow(f,s,a)
    ref=np.load(P2/f'{s}_{a}.npz')
    for k in 'obs ac dose cut'.split():np.testing.assert_allclose(obs[k][:,:11],ref[k],rtol=0,atol=0)
    np.testing.assert_allclose(f['pred'][:,:,:11],ref['pred'],rtol=0,atol=0)
    post=obs['post'][:,[0,3,-2,-1]]
    np.testing.assert_allclose(post,ref['post'],rtol=0,atol=0)
    print('development',s,a,process_time()-t,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':check(865000,8192)
    else: run(sys.argv[1],*map(int,sys.argv[2:]))
