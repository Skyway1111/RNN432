from dispersion_bank import *
def localcheck(job,check=False):
    s,age=job
    path=fn(s,age,'limits')
    if path.exists():return job
    v=np.load(fn(s,age,'model'))
    a,first,sc,H=[v[k] for k in ('a','first','sc','H')]
    exact=np.stack([matched(a,first,sc,H,s,age,8192,4096,j,check) for j in range(2)])
    w=field.unpack(a[0],16,10)
    samples=np.random.default_rng(s+41000000+age).normal(size=(16384,10))
    iid=sum(local_data(w,first,sc,H,x) for x in np.split(samples,16))/len(samples)
    if check:
        truth=np.load(spath/f'pair-pilot-{s}-{age}.npz')
        np.testing.assert_allclose(truth['local'],v['local'])
        old=spath/f'cond-{s}-{age}.npz'
        if old.exists():np.testing.assert_array_equal(np.load(old)['exact'],exact[0])
    save(path,exact=exact,iid=iid)
    return job
def ext(a,init,dt,age,s,trial,base):
    # identical initial states, half later rate, double later batch, extra jump averaging and amplification
    seed=s+age*10+trial*1000000
    rng=np.random.default_rng(seed+31000000)
    extra=np.random.default_rng(seed+61000000)
    bits=np.random.default_rng(seed+71000000)
    arms=[a,init,a,init,init,init]
    out=np.stack([np.stack(arms)[:,0]]*len(dt))
    for i,e in enumerate(dt[1:],2):
        x,y=gj.batch(10,rng)
        xb,yb=gj.batch(10,extra,3072)
        x2=np.vstack([x,xb[:1024]]);y2=np.hstack([y,yb[:1024]])
        for j,state in enumerate(arms):
            w=field.unpack(state[0],16,10)
            X,Y=(x2,y2) if 2<=j<4 else (x,y)
            h,p,f=jumps.residuals(w,X,Y)
            if j==4:
                ref=field.unpack(base[i-2],16,10)
                F=field.states(ref,x)[0][1:]>0
                FB=field.states(ref,xb)[0][1:]>0
                g=jumps.gradient(w,x,h,p,F)+.25*jumps.correction(w,x,h,p,f,F)
                g+=.75*jumps.correction(w,xb,*jumps.residuals(w,xb,yb),FB)
            else:
                g=jumps.gradient(w,X,h,p,f)
                if j==5:g+=jumps.correction(w,x,h,p,f,F,2*bits.integers(2,size=len(x))-1)
            arms[j]=gj.update(state,g,.5*e if j<2 else e,i+age)
            out[i-1,j]=arms[j][0]
    return out
@cache
def decision_panel():
    x=np.vstack([np.random.default_rng(k).normal(size=(4096,10)) for k in (874955,874956)])
    return x,x.argsort(1)[:,-2]
def judge(vector):
    w=field.unpack(vector,16,10)
    x,_=decision_panel()
    h=np.zeros((len(x),16))
    for col in x.T:h=np.maximum(h@w.Wh.T+col[:,None]*w.Wi,0.)
    return (h@w.Wo.T).argmax(1)
def choice_check(actual,bases,idx):
    _,truth=decision_panel()
    vals=[]
    for t in STEPS:
        a=np.stack([judge(q) for q in bases[t]])[idx]
        y=np.stack([judge(q) for q in actual[t]])
        vals.append(np.stack([np.sum(y!=a,1),np.sum(y==truth,1),np.sum(a==truth,1),np.sum((y!=a)&(y==truth),1)]))
    return np.stack(vals,axis=2)
def single(s,t,q,trial,check=False):
    a,first,dt,H,sc,delta=[q[k] for k in ('a','first','dt','H','sc','delta')]
    path,counts=suffix(a,first,dt,t,sc,H,s,trial)
    more=ext(a,first[1],dt,t,s,trial,path[:,0])
    actual=np.concatenate([path[:,1:],more[:,[1,3,4,5]]],axis=1)
    bases=np.concatenate([path[:,:1],more[:,[0,2]]],axis=1)
    indices=np.array([0]*24+[1,2,0,0])
    diff=actual-bases[:,indices]
    def energy(x):
        z=x.reshape(-1,432)
        return np.einsum('ij,ij->i',z@H,z).reshape(x.shape[:-1]).T
    power=energy(diff)
    metric=energy(diff-delta.transpose(1,0,2))
    switch=energy(actual[:,5:11]-actual[:,12:18])
    single=energy(actual[:,18:24]-actual[:,12:18])
    length=np.sum((diff/sc)**2,axis=2).T
    if check:
        if trial<2:
            prev=np.load(spath/f'pair-pilot-{s}-{t}.npz')
            np.testing.assert_allclose(prev['actual'][trial],power[:24],rtol=1e-10,atol=1e-16)
            np.testing.assert_allclose(prev['free'][trial],switch,rtol=1e-10,atol=1e-16)
            np.testing.assert_allclose(prev['residual'][trial],metric[:11],rtol=1e-10,atol=1e-16)
            np.testing.assert_array_equal(counts.T,prev['count'][trial])
        np.testing.assert_array_equal(actual[1,5:11],actual[1,18:24])
        np.testing.assert_allclose(metric[:,0],0.,atol=1e-25)
    decisions=choice_check(actual,bases,indices)
    trajectory=np.concatenate([bases,actual],axis=1)
    return dict(energy=power,err=metric,length=length,switch=switch,once=single,count=counts.T,
                choice=decisions,ends=trajectory[STEPS],sha=np.frombuffer(sha256(trajectory.tobytes()).digest(),dtype='u1'))
def runone(job,check=False):
    s,t=job
    path=fn(s,t,'actual')
    if path.exists():return job
    q=dict(np.load(fn(s,t,'model')))
    rows=[single(s,t,q,trial,check) for trial in range(REPS)]
    data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    save(path,**data)
    return job
if __name__=='__main__':
    args=sys.argv[1:];tasks=group(args)
    if 'check' in args:
        task=(865000,4096)
        for action in (localcheck,runone):
            tic=process_time()
            action(task,True)
            print(action.__name__,process_time()-tic,flush=True)
        digests([task],'actual')
    else:
        for tag,action in [('limits',localcheck),('actual',runone)]:
            if tag in args:
                if 'digest' not in args:dispatch(tasks,action)
                digests(tasks,tag)
