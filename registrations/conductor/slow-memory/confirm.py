"""Independent input-sector, optimizer and donor-substitution checks."""
from metrics import *
from independent import angular,rate,gradient_check
import torch
torch.set_num_threads(1)
def eligibility():
    data=[np.load(DIR/f'i{s}.npz') for s in STARTS]
    initial=np.stack([a['initial'] for a in data])
    W=initial[:,0]
    x=np.array([1.,-1.])
    a=W[:,:2];p=W[:,6:8]-W[:,8:]
    h=np.maximum(a[:,None]*x[:,None],0.)
    q=h@W[:,2:6].reshape(-1,2,2).transpose(0,2,1)+x[:,None]*a[:,None]
    ok=(a*p>0).all(1)&(a.prod(1)<0)&(q>0).all((1,2))
    np.testing.assert_array_equal([d['eligible'] for d in data],ok)
    return initial[ok],np.array(STARTS)[ok]

def fork_checks(src):
    w=src['arms'][:,:,0]
    a=w[:,:,:2]
    r=w[:,:,2:6].reshape(*a.shape,2)
    e=w[:,:,6:8]-w[:,:,8:]
    p=np.maximum(a,0)
    f=(p*e).sum(-1)/(a*e).sum(-1)
    S=(a*e).sum(-1)
    h=np.stack([p,np.maximum(-a,0)],axis=2)
    z=h@r.swapaxes(-1,-2)
    cutoff=-(z@e[...,None])[...,0]/S[:,:,None]
    direct=z+cutoff[...,None]*a[:,:,None]
    lam=np.maximum(e[:,:,None],0)*direct
    l=lam.sum(-1)
    assert (direct>0).all()
    ref=lambda x,letters,j=0:np.testing.assert_allclose(x[:,[names.index(u) for u in letters]],np.repeat(x[:,j:j+1],len(letters),axis=1),atol=1.e-11,rtol=1.e-10)
    ref(cutoff,'HFUVZLKXT')
    ref(f,'HZLX');ref(f,'FUV',1);ref(a,'FZB');ref(a,'HUV',1)
    ref(S,'HFUVLKXT');ref(S,'Z',1);ref(l,'HFUVLKXT');ref(l,'Z',1)
    ref(w[:,:,6:],'B',1)
    ref(src['arms'][:,:,1:],'FVZBLKXT')
    g=a[:,1]/a[:,0]
    for j in (2,4):
        for k,exponent in [(1,-1),(2,-2)]:
            x=src['arms'][:,0,k]
            y=src['arms'][:,j,k]
            np.testing.assert_allclose(y[:,:2],x[:,:2]*g**exponent)
            np.testing.assert_allclose(y[:,2:6].reshape(-1,2,2),x[:,2:6].reshape(-1,2,2)*(g[:,:,None]/g[:,None])**exponent)
            np.testing.assert_allclose(y[:,6:].reshape(-1,2,2),x[:,6:].reshape(-1,2,2)*g[:,None]**(-exponent))
    mu,fl,overlap=margin(w,w[:,:1])
    assert np.isfinite(mu).all() and (mu>=0).all()
    keep=[names.index(u) for u in 'HLX']
    assert np.max(mu[:,keep])<1.e-20
    assert np.max(fl[:,[names.index(u) for u in 'HFUVZLKXT']])<1.e-13
    print('direct count',w.shape,'max margin energy on HLX',mu[:,keep].max(),'max joint',np.max(overlap[:,[names.index(u) for u in 'HFUVLKXT']]))
    rng=np.random.default_rng(3340201)
    x=rng.normal(size=(8192,2))
    for j in [0,5,50,109]:
        hs=np.maximum(x[:,0,None]*a[j,:,None],0.)
        u=np.maximum(hs@r[j].swapaxes(-1,-2)+x[:,1,None]*a[j,:,None],0.)
        z=(u@e[j,:,:,None])[...,0]
        np.testing.assert_allclose(z[keep],np.repeat(z[:1],3,axis=0),atol=1.e-11)
        h=np.array([names.index(u) for u in 'HFUVZLKXT'])
        np.testing.assert_array_equal(z[h]>=0,np.broadcast_to(z[0]>=0,z[h].shape))
        assert (np.abs((z-z[:1])**2).mean(1)/(mu[j]+1.e-9)<1.2).all()
    print('sampled margins, decisions exact',flush=True)

def replay(s,q,ref,post):
    phase=2 if post else 1
    rng=np.random.default_rng([s,phase])
    src=q.copy()
    if post:
        stops=POST
        age=FORK
        lr=np.broadcast_to(response.rates(2,FORK,TOTAL-FORK)[:,None],(TOTAL-FORK,len(q)))
    else:
        stops=CROSS
        age=AGE
        lr=rates()[:FORK-AGE,:2]
    n=len(q)
    op=kernel(BASE/'long.cpp','step',(INT,INT,INT,F64,F64,F64,F64,I32,F64),*o.FLAGS)
    buf=np.empty((512*n,3,10));bad=np.zeros(n,np.int32);peak=np.zeros(n)
    t=age
    mx=np.zeros(3)
    for j,stop in enumerate(stops):
        exact=np.zeros(n)
        while t<stop:
            size=min(512,stop-t)
            x=rng.normal(size=(size,2,1024))
            op(t,size,n,x,np.ascontiguousarray(lr[t-age:t-age+size]),src,buf,bad,peak)
            t+=size
            if t>stop-2048:
                exact+=angular(buf[:size*n,0]).reshape(size,n).sum(0)/2048
        for k,v in enumerate(buf[-2*n:-n]):
            tick=t-1
            if not post and k==1 and 16384<=tick<STOP:tick=16384+STOP-1-tick
            out=gradient_check(v,x[-1],rate(tick),t-1)
            mx=np.maximum(mx,np.max(abs(out-src[k]),1))
        np.testing.assert_array_equal(src,ref['state'][j])
        np.testing.assert_allclose(exact,ref['error'][j],rtol=1e-10,atol=5.e-16)
    assert max(mx)<1.e-11
    print('replayed',s,phase,'max autograd',mx,flush=True)
def run(head):
    t=process_time()
    if head:
        q,keys=eligibility()
        src=dict(np.load(DIR/'forecast.npz'))
        np.testing.assert_array_equal(src['seeds'],keys)
        fork_checks(src)
        for j in (0,len(keys)-1):
            s=keys[j]
            np.testing.assert_array_equal(next(o.checkpoints(int(s),[AGE])),q[j])
            replay(s,np.stack([q[j],q[j]]),dict(np.load(DIR/f'i{s}.npz')),False)
    else:
        src,pre,obs=read()
        z=np.concatenate((pre['state'][:,:,:,0].reshape(-1,10),src['arms'][:,:,0].reshape(-1,10),obs['state'][:,:,:,0].reshape(-1,10)))
        np.testing.assert_allclose(angular(z),1-o.solve(z)['first'],atol=1.e-15)
        assert np.all(o.oriented(z))
        print('all sectors',len(z),flush=True)
        for j in (0,38,111):
            replay(src['seeds'][j],src['arms'][j],{k:v[j] for k,v in obs.items()},True)
    print('CPU',process_time()-t)
if __name__=='__main__':run('head' in sys.argv)
