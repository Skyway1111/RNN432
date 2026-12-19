from jump_plan import *
from scipy.special import ndtr
def count(w,wd,x):
    # exact conditional probability of a mask disagreement, averaged over prefixes
    ha=np.zeros((len(x),len(w.Wi)));hb=ha.copy();total=np.zeros(len(x))
    for col in x.T:
        q=ha@w.Wh.T;r=hb@wd.Wh.T
        z=np.abs(ndtr(q/w.Wi)-ndtr(r/wd.Wi))
        total+=np.where(w.Wi*wd.Wi<0,1-z,z).sum(1)
        ha=np.maximum(q+col[:,None]*w.Wi,0)
        hb=np.maximum(r+col[:,None]*wd.Wi,0)
    return total.mean()
def per_row(q,z,x,inherit=None):
    d,n=z
    h=torch.zeros((len(x),d),dtype=torch.float64)
    u=torch.tensor(q.copy(),dtype=torch.float64).repeat(len(x),1).requires_grad_()
    a=u[:,:d];r=u[:,d:d*(d+1)].reshape(-1,d,d);o=u[:,-d*n:].reshape(-1,n,d)
    gates=[]
    for k,t in enumerate(x.T):
        v=a*t[:,None]+(r@h[:,:,None])[:,:,0]
        h=torch.relu(v)
        gates.append(v.detach()>0)
        if inherit is not None:h=h.detach()+(v-v.detach())*inherit[k]
    g=(o@h[:,:,None]).squeeze(-1)
    if inherit is False:return g.detach(),gates
    loss=ce(g,x.topk(2).indices[:,1],reduction='sum')
    return torch.autograd.grad(loss,u)[0],gates
def verify(s,z,k):
    tic=process_time();d,n=z
    prior=dict(np.load(target(s,z,'prior')))
    a,c=prior['a'][0],prior['b'][0,0];sc=prior['sc']
    w=field.unpack(a,d,n);q=field.unpack(c,d,n)
    torch_s=torch.from_numpy(sc)
    xx=torch.randn((2**k,n),dtype=torch.float64,generator=torch.Generator().manual_seed(s+27000000))
    C=count(w,q,xx.numpy())
    S=0.;E=0.;check=0.
    for x in xx.split(512):
        natural,A=per_row(a,z,x)
        v,D=per_row(c,z,x)
        B,_=per_row(c,z,x,A)
        S+=((B-natural)*torch_s).square().sum().item()
        E+=((v-B)*torch_s).square().sum().item()
        if s<starts.start:
            u=local(w,q,x.numpy(),sc)
            np.testing.assert_allclose(u[:,3],((v-B)*torch_s).square().sum(1).numpy(),atol=1.e-10,rtol=1.e-10)
    v=prior['v'][:,0].sum((0,1))
    empirical=np.load(target(s,z,'local'))['local'][0]
    return np.array([v[0],empirical[0],C,v[0]+(w.Wi*q.Wi<0).sum(),v[3],empirical[3],E/len(xx),empirical[4],S/len(xx)])
def check(g):
    for z in sizes[::-1]:
        tic=process_time()
        x=np.stack([verify(s,z,15) for s in g])
        save(arena/f'verified{z[0]}{len(g)}.npz',x=x)
        print(z,len(g),'mean values Cpred Corig Ccond Ccorr Jpred Jorig Jfresh Sorig Sfresh',x.mean(0),'C MAE',abs(x[:,0]-x[:,2]).mean(),abs(x[:,3]-x[:,2]).mean(),'cost',process_time()-tic,flush=True)
if __name__=='__main__':check(starts if 'all' in sys.argv else [865010])
