from jump_local import *

def torch_differential(st,z,xy,mask=None):
    x,y=map(torch.from_numpy,xy)
    u=torch.tensor(st[0],requires_grad=True)
    d,n=z
    a=u[:d];r=u[d:d+d*d].view(d,d);o=u[d+d*d:].view(n,d)
    a= a.view(1,-1)
    h=torch.zeros((len(x),d),dtype=x.dtype)
    for i,t in enumerate(x.T):
        z0=t[:,None]*a+h@r.T
        h=z0.relu() if mask is None else z0.detach().relu()+torch.from_numpy(mask[i])*(z0-z0.detach())
    loss=ce(h@o.T,y)
    loss.backward()
    return u.grad.detach().numpy()
def adam_torch(st,g,k,lr):
    p=torch.nn.Parameter(torch.tensor(st[0]))
    opt=torch.optim.AdamW([p],lr=lr,weight_decay=.001)
    opt.state[p].update(step=torch.tensor(float(k-1)),exp_avg=torch.tensor(st[1]),exp_avg_sq=torch.tensor(st[2]))
    p.grad=torch.tensor(g)
    opt.step()
    return np.stack([p.detach().numpy(),opt.state[p]['exp_avg'].numpy(),opt.state[p]['exp_avg_sq'].numpy()])
def verify(q,z,s):
    a,b,eta=start(q,z,s)
    xy=batch(z[1],np.random.default_rng(s+5000000))
    base=field.unpack(a[0],*z)
    H,P,F=forward(base,xy)
    # force at least one discrepancy even in a tiny model
    a0,b0=initial(q,z,s)
    for k,grad0 in enumerate((a0,b0)):
        row=batch(z[1],np.random.default_rng(s+(3+k)*1000000))
        g=torch_differential(q,z,row)
        np.testing.assert_allclose(g,grad0,atol=1e-12,rtol=1.e-10)
        step=adam_torch(q,g,AGE+1,eta[0])
        np.testing.assert_allclose(step,a if k==0 else b[0],atol=1.e-13,rtol=1.e-11)
    altered=F.copy();altered[-1,:100]=~F[-1,:100]
    for st in (b[0],b[-1]):
        w=field.unpack(st[0],*z);h,p,f=forward(w,xy)
        G=mean_grad(w,xy[0],h,p,f)
        for mask in (f,F,altered):
            g=mean_grad(w,xy[0],h,p,mask)
            val=torch_differential(st,z,xy,mask)
            np.testing.assert_allclose(g,val,atol=1.e-13,rtol=1.e-10)
            j=split_j(w,xy[0],h,p,f,mask)
            np.testing.assert_allclose(G-j,g,atol=1.e-13)
            zt=update(st,g,eta[1],AGE+2)
            np.testing.assert_allclose(zt,adam_torch(st,val,AGE+2,eta[1]),atol=1.e-13,rtol=1.e-10)
    if z[0]==2:
        w=field.unpack(b[0,0],*z)
        sc=response.scale(q[2],AGE)
        v1=integrate2(base,w,sc)
        v2=integrate2(base,w,sc,96,128)
        print('integration check',s,np.max(abs(v2-v1)),flush=True)
    print('autograd and update passed',s,z,flush=True)
if __name__=='__main__':
    for z in sizes:
        for s in (865000,865005,865010):
            q=old(s,z);verify(q,z,s)
            if s==865000:
                v=areas(q,z,s)
                t=multiple(q,z,s,v,end=3)
                assert np.isfinite(t).all()
                print('arms',jobs,'shape',t.shape,flush=True)
