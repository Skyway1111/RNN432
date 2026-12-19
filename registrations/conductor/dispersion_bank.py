from spread_reference import *
from pulse_choices import pair_features
from scipy.special import ndtr
REPS=4
ARMS0=['X','N','P','Q','R','j+','j-','c+','c-','r+','r-']
ARMS1=['F','fj+','fj-','fc+','fc-','fr+','fr-','oj+','oj-','oc+','oc-','or+','or-']
ARMS2=['H','D','B','J']
ARMSALL=ARMS0+ARMS1+ARMS2
STEPS=np.array([4,16,64])-1
def project(w,sc,U,r=80):
    x=gj.panel(10,874950,14)
    gap,idx,j=pair_features(w,x)
    # leading first-order disagreement for a symmetric interval about the nearest tie
    k=len(x)//16
    order=np.argpartition(gap,k)[:k]
    limit=gap[order].max()
    assert limit>0.
    return (j[order]*sc)@U,1./(2*len(x)*limit)
def estimate_joint(mu,cov,gap):
    X,b=gap
    rank=cov.shape[1]
    y=mu[STEPS]@X.T
    x=X[:,:rank]
    v=np.stack([np.einsum('ij,ij->i',x@Q,x) for Q in cov])
    return b*np.stack([conv(y,v).sum(1),np.abs(y).sum(1)])
def pred_path(lam,dt,age,Q,mu,gap,batch,mode,extra=1.,only=0):
    r=DR
    curve,S=path_stats(lam,dt,age,Q,mu,batch,r,mode=mode,extra=extra,store=True,only=only)
    choices=estimate_joint(mu,S,gap)
    return curve,choices
def stresses(prior,s,age):
    a,first,dt,sc,H,lam,U,Q,basis,mu,shapes=prior
    root=field.unpack(a[0],16,10)
    gap=project(root,sc,U)
    local=mean_law(mu,Q,lam)
    vals=[];answers=[]
    for i,u in enumerate(mu):
        predicts=pred_path(lam,dt,age,Q,u,gap,1024,'full')
        vals.append(predicts[0]);answers.append(predicts[1])
    # F and all six fixed masks, then only the first step has fresh derivative changes
    for k in [1,*range(5,11)]:
        vals.append(np.column_stack([mu[k]**2@lam,np.zeros((len(dt),3))]))
        answers.append(np.stack([answers[k][1]]*2))
    for k in range(5,11):
        value=pred_path(lam,dt,age,Q,mu[k],gap,1024,'full',only=2)
        vals.append(value[0]);answers.append(value[1])
    # mean path under half rate after the initial update
    half=dt.copy();half[1:]*=.5
    less=response.propagate(lam,half[1:],age+1,*basis[1])
    alt=[(less,half,1024,1.),(mu[1],dt,2048,1.),(mu[1],dt,1024,.25),(mu[1],dt,1024,2.)]
    for u,t,b,m in alt:
        v,c=pred_path(lam,t,age,Q,u,gap,b,'full',extra=m)
        vals.append(v);answers.append(c)
    # rivals using deterministic path only, or removing off-diagonal covariance
    variants=[]
    for u,t,b,m in [(mu[0],dt,1024,1.),(mu[1],dt,1024,1.),*alt]:
        variants.append(np.stack([path_stats(lam,t,age,Q,u,b,DR,mode=mode,extra=m) for mode in ('direct','diag')]))
    baseline=mu**2@lam
    delta=np.concatenate([mu,mu[[1,*range(5,11),*range(5,11)]],np.stack([u[0] for u in alt])],0)@U.T*sc
    energy=np.stack(vals)
    np.testing.assert_allclose(energy[:,:,0]-energy[:,:,1],np.einsum('ijk,ijk->ij',delta@H,delta),rtol=1e-9,atol=1e-16)
    peak=dt.max()*lam[0]
    return dict(a=a,first=first,dt=dt,H=H,sc=sc,local=local,shapes=shapes,metric=energy,choices=np.stack(answers),variants=np.stack(variants),peak=np.array(peak),delta=delta)
def source(s,age):
    if s<series.start:return np.load(datafile(s,(16,10)))['states'][ages.index(age)]
    return np.load(pfile(s))['states'][ages0.index(age)]
def fn(s,age,tag):
    return spath/f'{tag}-{s}-{age}.npz'
def bank(job,check=False):
    s,age=job
    f=fn(s,age,'model')
    if f.exists():return s,age
    q=source(s,age)
    prior=prepare(q,s,age)
    vals=stresses(prior,s,age)
    if check:
        assert len(vals['metric'])==len(ARMSALL)
        old=spath/f'pair-pilot-{s}-{age}.npz'
        if old.exists():
            ref=np.load(old)
            np.testing.assert_allclose(ref['energy'],vals['metric'][:11],rtol=1e-10,atol=1.e-20)
            np.testing.assert_allclose(ref['local'],vals['local'],rtol=1e-10,atol=1.e-20)
    assert all(np.isfinite(v).all() for v in vals.values())
    save(f,**vals)
    return s,age
def dispatch(tasks,action,threads=2):
    tic=process_time()
    with ThreadPoolExecutor(threads) as pool:
        for s,age in pool.map(action,tasks):
            print(action.__name__,s,age,round(process_time()-tic,3),flush=True)
def digests(tasks,tag):
    hs={}
    for s,age in tasks:
        with np.load(fn(s,age,tag)) as src:
            for name,v in src.items():
                assert np.isfinite(v).all()
                hs.setdefault(name,sha256()).update(v.tobytes())
    for label,h in sorted(hs.items()):print(tag,label,h.hexdigest())
def group(args,choose=series):
    seeds=choose if 'main' in args else range(865000,865012) if 'dev' in args else [865000]
    if 'odd' in args:seeds=seeds[1::2]
    if 'even' in args:seeds=seeds[::2]
    return [(s,t) for s in seeds for t in ages0]
if __name__=='__main__':
    args=sys.argv[1:];tasks=group(args)
    if 'digest' not in args:
        if 'dev' in args or 'main' in args:dispatch(tasks,bank)
        else:
            for j in tasks:
                tic=process_time();bank(j,True);d=np.load(fn(*j,'model'))
                print(j,d['peak'],d['metric'][:,16:,0].mean(1),d['choices'][1],process_time()-tic,flush=True)
    digests(tasks,'model')
