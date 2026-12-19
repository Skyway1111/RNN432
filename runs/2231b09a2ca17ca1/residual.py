"""Finite-gap residual beyond the steep paired-center approximation."""
from intermit import *


@cache
def integral():
    return kernel(__file__,'integrate',(INT,INT,INT,F64,F64,F64,F64),'-march=native','-O3')


@cache
def nodes(n):
    x,w=np.polynomial.legendre.leggauss(n)
    u=.5*(x+1)
    return np.column_stack((48*u*u,48*w*u))


@cache
def intervals(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return np.column_stack((.5*(x+1),.5*w))


def centered(theta,n=24,k=8):
    a,b,lam,c=centers.coord(theta)
    assert np.all(lam>0)
    z=np.zeros((len(a),42))
    integral()(len(a),n,k,nodes(n),intervals(k),np.column_stack((a,b,lam)),z)
    f=z[:,:6]
    return f,z[:,6:].reshape(-1,6,6)-2*f[:,:,None]*f[:,None,:]


def check():
    start=np.stack([next(overlap.checkpoints(DEV+800+i,[AGE])) for i in range(8)])
    start=np.stack([s for s in start if overlap.eligible(s[0])])
    th,m,v=centers.pack(start,AGE)
    x=centers.rebuild(th,c=np.broadcast_to([1.,-1.],(len(th),2)))
    a,b,lam,c=centers.coord(x)
    F,Q=centers.flux(x,64)
    ref,K=centered(x,64,32)
    print('n',len(th),'slope and lambda',np.c_[a,b,lam].round(3))
    print('mean gradient previous integration and new positive-gap integration max abs',abs(F-ref).max())
    print('vs floor',np.diagonal(K[:,4:,4:],axis1=1,axis2=2)*(a+b)[:,None]/(centers.H0*FLOOR))
    print('min eig',np.linalg.eigvalsh(K).min())
    for n,k in [(12,6),(18,8),(24,8),(32,12),(48,20)]:
        f,q=centered(x,n,k)
        print('order',n,k,'max mean and cov relative error',abs((f-ref)/ref).max(),np.linalg.norm(q-K)/np.linalg.norm(K))
    assert abs(F-ref).max()<1.e-10 and np.linalg.eigvalsh(K).min()>-1.e-12


if __name__=='__main__' and sys.argv[1]=='check':
    check()


def correction(setup,theta,J,F,D,L,*,force=True,power=True,odd=False):
    # Restricted to pair in m and iid in v. Match the full projected dose at zero displacement.
    assert np.all(setup[:,8:10]==0) and np.all(setup[:,10:12]==1)
    g=J@L
    if power:
        raw,cov=centered(theta,32,10)
        K=(g.transpose(0,2,1)@cov@g)/1024
        K[:,[0,1],[0,1]]-=((FLOOR*centers.H0/1024)/setup[:,0,None])
        setup[:,5:8]=K[:,[0,0,1],[0,1,1]]
    drive=np.einsum('ni,nij->nj',F,g)-.001*np.einsum('ni,nij->nj',theta/D,L)
    coeff=np.zeros((len(J),2,2))
    if odd:
        r=2*(g[:,0]+g[:,1])/setup[:,:1]
        # The gap residual and the displacement term share the same example.
        coeff=(r[:,None]+np.diag([1.,-1.]))*(-(np.log(2)-.5)/1024*setup[:,1,None,None])
    return np.column_stack((setup,drive if force else drive*0,coeff.reshape(-1,4)))


VARIANTS=('AN-','AN','AN+')
CONDITIONS=('base','power','drift','both','odd')


def study(states,seed,reps=64):
    q=[]
    for mode in CONDITIONS:
        fn=None if mode=='base' else partial(correction,force=mode!='power',power=mode!='drift',odd=mode=='odd')
        p=predict_mc(states,seed,VARIANTS,reps,correction=fn)
        q.append(p)
    return {k:np.stack([s[k] for s in q],1) for k in q[0]} | dict(delta=np.stack([s['delta'] for s in q[1:]],1))


def pilot():
    d=load(ROOT/'tiny_start.npz')
    base=load(ROOT/'tiny_pred.npz')
    measured=load(ROOT/'tiny_post.npz')
    states=d['start'][d['keep']][:16]
    z=predict_mc(states,[2333401,0],reps=64)
    for k in z:np.testing.assert_array_equal(z[k],base[k][:16])
    print('frozen full motion repeat exact on first 16 starts')
    stats=study(states,[2333401,0])
    ids=[RULES.index(k) for k in VARIANTS]
    ev=measured['error'][:16,ids,-1].sum(-1)
    print('pilot first 16 P1 observed',ev.mean(0))
    for mode,x in zip(CONDITIONS,stats['error'].transpose(1,0,2,3,4)):
        pred=x[:,:,-1].sum(-1)
        print(mode,'average and RMSE',pred.mean(0),np.sqrt(((pred-ev)**2).mean(0)))
    print('max clamp',stats['clip'].max((0,2,3)))
    print('mean displacement by contrast',stats['delta'][:,:,:,-1].mean(0))
    print('CPU',process_time())


if __name__=='__main__' and sys.argv[1]=='pilot':
    pilot()


def forecast():
    import small
    d=small.acquire(2338000,192)
    seeds=d['seeds'][d['keep']]
    w=d['start'][d['keep']]
    stats=[]
    for i in range(0,len(w),16):
        stats.append(study(w[i:i+16],[2337800,i]))
        print('residual forecasts',i+len(stats[-1]['w']),'CPU',round(process_time(),2))
    out=small.combine(stats)
    assert all(np.isfinite(v).all() for v in out.values())
    put(ROOT/'resid_start.npz',**d)
    put(ROOT/'resid_pred.npz',seeds=seeds,methods=np.array(CONDITIONS),arms=np.array(VARIANTS),**out)


def observe():
    d=load(ROOT/'resid_start.npz')
    f=load(ROOT/'resid_pred.npz')
    seeds=d['seeds'][d['keep']]
    np.testing.assert_array_equal(seeds,f['seeds'])
    rows=[]
    for i,(s,z) in enumerate(zip(seeds,d['start'][d['keep']])):
        trials=[]
        for j in [1,2]:
            path,q=fork(z,[int(s),j],rules=VARIANTS)
            out=measures(path)
            flat=path.reshape(-1,10)
            assert not out['losses'].any() and not out['disjoint']
            geom=overlap.solve(flat)
            offset=(geom['cut']-[1.,-1.]).reshape(len(path),len(VARIANTS),2)
            approx=(np.pi**2/6/geom['margin'].sum(1)**2).reshape(len(path),len(VARIANTS))
            def aggregate(x):
                return np.stack([x[t//2:t].mean(0) for t in TAPS],1)
            trials.append(dict(**out,delta=aggregate(offset),simple=aggregate(approx)))
        rows.append({k:np.stack([v[k] for v in trials]) for k in trials[0]})
        if (i+1)%32==0:print('residual follow-up',i+1,'CPU',round(process_time(),2))
    put(ROOT/'resid_obs.npz',seeds=seeds,**{k:np.stack([v[k] for v in rows]) for k in rows[0]})


if __name__=='__main__' and sys.argv[1] in ('forecast','observe'):
    dict(forecast=forecast,observe=observe)[sys.argv[1]]()
