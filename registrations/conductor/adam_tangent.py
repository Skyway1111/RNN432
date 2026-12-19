"""Causal teacher change, linearized feedback and rank decompositions."""
from adam_score import *
from scipy.linalg import eigh
def jac(w,x):
    a,r,o=w
    h,p=field.states(w,x)
    b=np.broadcast_to(o,(len(x),10,16))
    v=np.empty((len(x),10,10,16))
    for j in reversed(range(10)):
        v[:,:,j]=b*(h[j+1][:,None]>0)
        if j:b=v[:,:,j]@r
    prev=np.ascontiguousarray(h[:-1].swapaxes(0,1))
    gr=v.swapaxes(2,3)@prev[:,None]
    ga=np.einsum('mkti,mt->mki',v,x)
    go=(np.eye(10)[None,:,:,None]*h[-1][:,None,None])
    J=np.concatenate([ga,gr.reshape(len(x),10,-1),go.reshape(len(x),10,-1)],-1)
    return p,J
def gram(w,x):
    H,K=0.,0.
    for i in range(0,len(x),512):
        p,J=jac(w,x[i:i+512])
        J-=J.mean(1,keepdims=True)
        y=J.reshape(-1,432)
        K+=y.T@y
        J-=np.einsum('mn,mnd->md',p,J)[:,None]
        J*=np.sqrt(p)[:,:,None]
        H+=y.T@y
    return np.stack([H,K/10])/len(x)
def test():
    print('tiny tests')
    tic=process_time()
    w=payload(1)['state']
    model=field.unpack(w[0],16,10)
    x=np.random.default_rng(863901).normal(size=(43,10))
    p,J=jac(model,x)
    z=np.random.default_rng(863902).normal(size=(43,10))
    flat=(z[...,None]*J).sum((0,1))/len(x)
    h1,h2=gram(model,x)
    pars=[torch.tensor(t,requires_grad=True) for t in model]
    a,r,o=pars
    h=torch.zeros((len(x),16),dtype=torch.double)
    for t in torch.tensor(x.T):h=torch.relu(h@r.T+t[:,None]*a)
    g=torch.autograd.grad(h@o.T,pars,torch.tensor(z))
    np.testing.assert_allclose(flat,field.pack([t.numpy() for t in g])/len(x),atol=1e-12)
    t=J@flat
    for h,pred in zip([h1,h2],[p,np.full_like(p,.1)]):
        parts=pred*(t-(t*pred).sum(1,keepdims=True))
        ref=(J*parts[:,:,None]).sum((0,1))/len(x)
        np.testing.assert_allclose(h@flat,ref,atol=2e-10)
    print('test pass',process_time()-tic)
    for i in (0,1):
        w=payload(i)['state']
        tic=process_time()
        matrices=gram(field.unpack(w[0],16,10),ndtri(qmc.Sobol(10,scramble=True,seed=863903).random_base2(13)))
        print('matrix',i,process_time()-tic)
        for A in matrices:
            scaler=(np.sqrt(w[2]/(1-.999**4096))+1e-8)**-.5
            S=A*scaler*scaler[:,None]
            l,u=eigh(S)
            print('eval max/min',l[0],l[-1], 'eta*top',.0025*l[::-1][:8], 'trace fraction',l[::-1].cumsum()[[0,1,3,7,15,31,63]]/l.sum())
def make():
    x=ndtri(qmc.Sobol(10,scramble=True,seed=863903).random_base2(14))
    tic=process_time()
    def one(s):
        path=dir0/f'gram{s}.npy'
        if path.exists():return s
        v=gram(field.unpack(payload(s)['state'][0],16,10),x)
        np.save(path.with_suffix('.tmp.npy'),v)
        os.replace(path.with_suffix('.tmp.npy'),path)
        return s
    with ThreadPoolExecutor(2) as pool:
        for s in pool.map(one,seeds):print(s,process_time()-tic,flush=True)
if __name__=='__main__':
    if 'make' in sys.argv:make()
    else:test()
