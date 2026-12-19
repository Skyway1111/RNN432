from spin_head import *
def locked(job,v,check=False):
    s,model=job
    w=v[:,1:3].reshape(-1,432).astype('f').astype(float)
    w[:,272:]=0
    arms=('a','R','aR')
    start=np.repeat(w[None],len(arms),axis=0)
    jobs=[]
    for freeze in arms:
        group=[]
        for p in w:
            branch=restart(model,p,1024)
            for key,param in zip('aR',branch[0][0].parameters()):
                if key in freeze:param.requires_grad_(False)
            group.append(branch)
        jobs.append(group)
    rng=t.Generator().manual_seed(s+2000000)
    for i in range(64):
        x=t.randn(1024,10,generator=rng)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        for group in jobs:
            for branch in group:zoo.update(branch,x,y)
    z=np.stack([[zoo.flat(row[0]) for row in group] for group in jobs])
    np.testing.assert_array_equal(z[0,:,:16],w[:,:16])
    np.testing.assert_array_equal(z[1,:,16:272],w[:,16:272])
    np.testing.assert_array_equal(z[2,:,:272],w[:,:272])
    if check:
        rng=t.Generator().manual_seed(s+2000000)
        for fi,k in enumerate(arms):
            rng.manual_seed(s+2000000)
            b=restart(model,w[0],1024)
            mask=np.zeros(432,bool)
            if 'a' in k:mask[:16]=True
            if 'R' in k:mask[16:272]=True
            for j in range(64):
                x=t.randn(1024,10,generator=rng)
                y=x.sort(dim=1,stable=True).indices[:,-2]
                zoo.update(b,x,y)
                vec=zoo.flat(b[0])
                vec[mask]=w[0,mask]
                t.nn.utils.vector_to_parameters(t.from_numpy(vec).float(),b[0].parameters())
            np.testing.assert_array_equal(zoo.flat(b[0]),z[fi,0])
    return z.reshape((3,3,2,432))

def predict_locks(v,check=False):
    base=v[:,1:3].reshape(-1,432).astype('f').astype(float)
    base[:,272:]=0.
    theta=np.tile(base,(3,1))
    mask=np.ones_like(theta).reshape(3,len(base),-1)
    mask[0,:,:16]=0
    mask[1,:,16:272]=0
    mask[2,:,:272]=0
    m=u=0
    for i,rate in enumerate(rates(16,1024,64),1):
        memo=[]
        g=descent(theta,(16,10),order=2,history=memo)
        extra=covariance(t.from_numpy(theta),16,10,memo)
        m=.9*m+.1*g;u=.999*u+.001*(g*g+extra)
        theta=theta+mask.reshape(theta.shape)*rate*((m/(1-.9**i))/(np.sqrt(u/(1-.999**i))+1e-8)-.001*theta)
    out=theta.reshape(3,3,2,432)
    if check:np.testing.assert_allclose(out[2],head(v)['head'][:,1:3,-1],atol=1e-13)
    return out
def devlock(s):
    tic=process_time()
    path=rot/f'lock-{s}.npz'
    x=panelset(866641)[:2048]
    q=dict(np.load(rot/f'spin-{s}.npz'))
    if not path.exists():
        p=predict_locks(q['v'],s==dev.start)
        a=locked(prepare(s),q['v'],s==dev.start)
        output(path,p=p,a=a)
    z=np.load(path)
    ans=q['choices'][0,:,1:3,-1]
    pred=q['choices'][2,:,1:3,-1]
    actual=alt_choices(z['a'],x)
    prior=alt_choices(z['p'],x)
    print(s,process_time()-tic,flush=True)
    return ans,pred,actual,prior
def report():
    ans,pred,actual,prior=map(np.stack,zip(*(devlock(s) for s in dev)))
    x=panelset(866641)[:2048]
    for k,freeze in enumerate(['a','R','aR']):
        y=actual[:,k]
        old=y!=ans
        p=prior[:,k]
        print(freeze,'actual vs full change',old.mean(),'pred hit',np.mean(p==y),'joint change recall',np.mean(((pred==ans)&(p==y))[old]))
        for key,v in [('true',y),('forecast',p)]:
            q=hits(v,x,dev)
            print(key,'direction',direction(q,0).mean(),'native',np.mean(v==x.argsort(1)[:,-2]))
    print('actual',direction(hits(ans,x,dev),0).mean(),np.mean(ans==x.argsort(1)[:,-2]))
if __name__=='__main__':
    if 'pilot' in sys.argv:devlock(dev.start)
    else:report()
