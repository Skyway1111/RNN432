"""Differentiate in PyTorch, integrate in original coordinates, and independently replay AdamW."""
from study import *
import torch
torch.set_num_threads(1)
def forward(p,u,d,n):
    a=p[...,:d]
    r=p[...,d:d*(1+d)].reshape(*p.shape[:-1],d,d)
    o=p[...,d*(1+d):].reshape(*p.shape[:-1],n,d)
    h=torch.zeros((*p.shape[:-1],d),dtype=p.dtype)
    for t in range(n):
        h=torch.relu((r@h[...,None])[...,0]+u[...,t,None]*a)
    return (o@h[...,None])[...,0]
def gauss(w,s,d,n,panel=4096):
    inp=np.random.default_rng([3459000,s,d,n]).normal(size=(panel,n))
    par=torch.as_tensor(w,dtype=torch.double)
    x=torch.as_tensor(inp)
    jac=torch.func.vmap(torch.func.jacrev(forward,0),in_dims=(None,0,None,None))
    H=0.
    for u in x.split(256):
        J=jac(par,u,d,n)
        p=forward(par,u,d,n).softmax(-1)
        L=torch.diag_embed(p)-p[:,:,None]*p[:,None]
        H+=torch.einsum('ijk,ijl->kl',J,L@J)
    return H.numpy()/len(x)
def predict(f):
    d,n,s=map(int,(f['d'],f['n'],f['seed']))
    age=int(f['age']);w,m,v=f['start']
    H=gauss(w,s,d,n)
    np.testing.assert_allclose(H.diagonal(),f['src'][3],rtol=2e-10,atol=1e-12)
    scale=1/(np.sqrt(v/(1-.999**age))+1e-8)
    u=f['edit'].copy()
    b0=np.zeros_like(u)
    tmp=[u.copy()]
    for i in range(STOPS[-1]):
        t=i+age
        rate=.04/d**.5*min(1.,t/16384)*max(.01,.01**(t/524288))
        b0=.9*b0+.1*(u@H.T)
        u-=rate*(.001*u+b0*scale/(1-.9**(t+1)))
        if i+1 in STOPS:tmp.append(u.copy())
    mx=np.max(abs(f['pred'][0]-tmp))
    assert mx<1.e-7
    # H is positive semidefinite. The predicted first update must leave the two projected targets alone.
    site=f['site']
    np.testing.assert_allclose(tmp[1][4:6,site],0.,atol=1e-9)
    print('independent H and propagation',s,d,n,mx,flush=True)
def train(seed,d,n,start,goal,age,stops,group=0,site=None):
    if age==0:xseed=[seed,d,n,0]
    else:xseed=[3459003,seed,d,n]
    rng=np.random.default_rng(xseed)
    w=torch.tensor(start[:,0,:],requires_grad=True)
    opt=torch.optim.AdamW([w],lr=.0001,weight_decay=.001,foreach=False)
    opt.state[w].update(step=torch.tensor(float(age)),exp_avg=torch.tensor(start[:,1]),exp_avg_sq=torch.tensor(start[:,2]))
    def state():
        return np.stack([w.detach().numpy(),opt.state[w]['exp_avg'].numpy(),opt.state[w]['exp_avg_sq'].numpy()],axis=1)
    mx=0.
    for j in range(stops[-1]):
        t=j+age
        x=torch.tensor(rng.normal(size=(1024,n)))
        target=(-x).argsort(1)[:,1]
        opt.zero_grad()
        opt.param_groups[0]['lr']=.04/np.sqrt(d)*min(1.,t/16384)*max(.01,.01**(t/524288))
        r=w[:,d:d*(1+d)].reshape(-1,d,d)
        o=w[:,d*(1+d):].reshape(-1,n,d)
        h=torch.zeros((len(w),1024,d),dtype=w.dtype)
        for col in x.T:
            h=torch.relu(h@r.transpose(-1,-2)+w[:,None,:d]*col[:,None])
        z=h@o.transpose(-1,-2)
        loss=torch.nn.functional.cross_entropy(z.reshape(-1,n),target.repeat(len(w)),reduction='sum')/len(x)
        loss.backward()
        opt.step()
        if j+1 in stops:
            expected=goal[list(stops).index(j+1)]
            err=np.max(abs(expected-state()))
            mx=max(mx,err)
            if err>1.e-7:print('mismatch',j+1,err,flush=True)
            np.testing.assert_allclose(expected,state(),rtol=5.e-8,atol=5.e-9)
        if j+1==16 and group:
            saved=state()
            if group==1:saved[:,:,site]=saved[:,:,site].mean(0)
            if group==2:
                val=saved[:,:,site].copy()
                saved[:]=saved.mean(0)
                saved[:,:,site]=val
            with torch.no_grad():
                w.copy_(torch.tensor(saved[:,0]))
                opt.state[w]['exp_avg'].copy_(torch.tensor(saved[:,1]))
                opt.state[w]['exp_avg_sq'].copy_(torch.tensor(saved[:,2]))
    return mx
def verify(f,out,arm,code):
    d,n,s=map(int,(f['d'],f['n'],f['seed']))
    site=int(f['site'])
    init=f['start']
    start=np.stack([init,init])
    start[:,0]+=np.array([1.,-1.])[:,None]*.005*f['edit'][arm]
    z=out['obs'][:,arm].copy()
    np.testing.assert_array_equal(start,z[0])
    if code:
        z[4:]=out['other'][1:,arm-4+2*(code-1)]
    mx=train(s,d,n,start,z[1:],4096,STOPS[1:],code,site)
    print('trajectory',s,d,n,arm,code,mx,flush=True)
def main(mode):
    t=process_time()
    if mode=='smoke':
        f=dict(np.load(DEV/'16_10_2304000.npz'))
        predict(f)
        r=replay(f)
        verify(f,r,4,1)
        verify(f,r,5,2)
        verify(f,r,6,0)
    elif mode=='before':
        assert lock('f')==(TEST/'lock').read_text().strip()
        for s in [3450000,3450095]:
            for d,n in DIMS:
                data=dict(np.load(name('f',s,d,n)))
                predict(data)
                if s==3450000:
                    a=np.zeros_like(data['start'])
                    a[0]=zoo.flat(zoo.initialize(s,(d,n)))
                    mx=train(s,d,n,a[None],data['start'][None,None],0,[4096])
                    print('from scratch',d,n,mx,flush=True)
    elif mode=='after':
        assert all(name('o',*j).exists() for j in alljobs())
        for d,n in DIMS:
            cases=[(3450000,0,0),(3450095,4,1)]
            if d==16 and n==10:cases.extend([(3450032,3,0),(3450011,6,0),(3450020,4,2),(3450053,5,1),(3450064,7,0)])
            for s,arm,code in cases:
                f=dict(np.load(name('f',s,d,n)))
                v=dict(np.load(name('o',s,d,n)))
                verify(f,v,arm,code)
    print('time',process_time()-t)
if __name__=='__main__':main(sys.argv[1])
