from spin_lock import *
flow_controls=('soft','linear','native','fixed','exchange')
def initials(seeds,other):
    x=np.stack([zoo.flat(zoo.initialize(s)) for s in seeds])
    c=np.concatenate([target(s)[2] for s in seeds])
    shift=np.stack([zoo.flat(zoo.initialize(s)) for s in other])
    args=dict(teacher=t.from_numpy(c))
    def flow(k):
        init=shift if k=='exchange' else x
        v=simulate(np.repeat(init,3,axis=0),(16,10),(512,1024),16,**args,**modes['soft' if k=='exchange' else k])
        return v.reshape(len(seeds),3,2,432)
    return dict(init=x,**{k:flow(k) for k in flow_controls})
def start_paths(group):
    t0=process_time()
    for i in range(0,len(group),8):
        seeds=group[i:i+8]
        paths=[rot/f'init-{s}.npz' for s in seeds]
        if all(p.exists() for p in paths):continue
        shifted=[group[(q+1)%len(group)] for q in range(i,i+len(seeds))]
        z=initials(seeds,shifted)
        for j,p in enumerate(paths):output(p,**{k:v[j] for k,v in z.items()})
        print('initial',seeds,process_time()-t0,flush=True)
    checksum(group,'init')
def checksum(group,tag):
    dig={}
    for s in group:
        with np.load(rot/f'{tag}-{s}.npz') as f:
            for k,v in f.items():
                assert np.isfinite(v).all()
                dig.setdefault(k,sha256()).update(v.tobytes())
    for k,h in dig.items():print('sha256',tag,k,h.hexdigest(),flush=True)
def train_body(job):
    s,_=job
    fn=rot/f'body-{s}.npz'
    if not fn.exists():
        np.testing.assert_array_equal(zoo.flat(job[1]),np.load(rot/f'init-{s}.npz')['init'])
        output(fn,body=bodies_train(job,s==testgroup.start),b=target(s)[0])
    return s
def design_all(job):
    s,_=job
    fn=rot/f'edit-{s}.npz'
    if not fn.exists():
        pool=np.load(rot/f'body-{s}.npz')['body']
        out=design_turn(s,pool[1:,1])
        v=out['v']
        o=head(v,s==testgroup.start)
        locks=predict_locks(v,s==testgroup.start)
        np.testing.assert_allclose(o['head'][:,1:3,-1],locks[2],atol=1e-13)
        np.testing.assert_array_equal(v[:,:,0:16],np.repeat(pool[1:,1,None,:16],len(arms),axis=1))
        np.testing.assert_array_equal(v[:,:,272:],np.repeat(pool[1:,1,None,272:],len(arms),axis=1))
        for a,b in ((1,3),(2,4),(7,9),(8,10)):
            np.testing.assert_allclose(abs(v[:,a]-v[:,0]),abs(v[:,b]-v[:,0]),atol=2e-15)
        output(fn,**out,**o,locks=locks,controls=control(s,v))
    return s
def suffix(j):
    s,_=j
    fn=rot/f'train-{s}.npz'
    if not fn.exists():
        v=np.load(rot/f'edit-{s}.npz')['v']
        check=s==testgroup.start
        a=repeat_job(j,v,verify=check)
        b=repeat_job(j,v,alt=True)
        l=locked(j,v,check=check)
        output(fn,a=a,b=b,l=l)
    return s
def evaluate_all(j):
    s,x=j
    fn=rot/f'eval-{s}.npz'
    if not fn.exists():
        e=dict(np.load(rot/f'edit-{s}.npz'))
        tr=np.load(rot/f'train-{s}.npz')
        a=tr['a'];v=e['v']
        u=evaluate(s,e,a,tr['b'],x)
        # Leave a or R at the edited pre-training value for acute controls
        full=e['new'][:,1:3,-1].copy()
        init=v[:,1:3].astype('f').astype(float)
        now=a[:,1:3,-1].copy()
        post=[]
        for w in [full,now]:
            for sl in (slice(0,16),slice(16,272),slice(0,272)):
                y=w.copy()
                y[:,:,sl]=init[:,:,sl]
                post.append(y)
        alt=np.stack([e[k][:,1:3] for k in ['plain','whiten','linear']]+post)
        output(fn,**u,locked=alt_choices(tr['l'],x),proposed=alt_choices(e['locks'],x),other=alt_choices(alt,x))
    return s
def run(group,mode):
    if mode=='init':
        start_paths(group)
        return
    tic=process_time()
    if mode=='eval':jobs=[(s,panelset(868700)) for s in group]
    else:jobs=[prepare(s) for s in group]
    fn=dict(body=train_body,edit=design_all,train=suffix,eval=evaluate_all)[mode]
    with ThreadPoolExecutor(2) as pool:
        for s in pool.map(fn,jobs):print(mode,s,process_time()-tic,flush=True)
    checksum(group,mode)
def test():
    start_paths(dev)
    values=np.stack([np.load(rot/f'spin-{s}.npz')['body'] for s in dev])[:,1:3+1]
    def contrast(w):return (w-np.roll(w,-1,axis=1))[:,:,:,16:272]
    y=contrast(values)
    for k in flow_controls:
        Q=np.stack([np.load(rot/f'init-{s}.npz')[k] for s in dev])
        x=contrast(Q)
        if k=='soft':
            np.testing.assert_allclose(Q[:2],initial_paths(dev[:2]),atol=5e-12)
        print(k,(.5+.5*np.sign(x)*np.sign(y)).mean((0,1,3)),flush=True)
    s=dev.start
    job=prepare(s)
    f=dict(np.load(rot/f'spin-{s}.npz'))
    output(rot/f'body-{s}.npz',body=f['body'])
    design_all(job)
    e=dict(np.load(rot/f'edit-{s}.npz'))
    for k in ('v','new','score','hidden','diagnostic'):np.testing.assert_array_equal(e[k],f[k])
    output(rot/f'train-{s}.npz',a=f['a'],b=f['b'],l=np.load(rot/f'lock-{s}.npz')['a'])
    evaluate_all((s,panelset(866641)[:2048]))
    q=dict(np.load(rot/f'eval-{s}.npz'))
    for k in ('choices','rho','z','win'):np.testing.assert_array_equal(q[k],f[k])
    print('All pilot outputs matched',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='dev':test()
    else:run(testgroup,sys.argv[1])
