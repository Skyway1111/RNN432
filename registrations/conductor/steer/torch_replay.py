"""Verify recurrence, selected contrasts and replay ordinary training with autograd."""
from registered import *
import torch
from time import process_time
torch.set_num_threads(1)
def replay(s,j,z):
    start=z[0,j]
    w=torch.tensor(start[:,0],requires_grad=True)
    opt=torch.optim.AdamW([w],betas=(.9,.999),lr=.01,weight_decay=.001,foreach=False)
    opt.state[w].update(step=torch.tensor(float(AGE)),exp_avg=torch.tensor(start[:,1]),exp_avg_sq=torch.tensor(start[:,2]))
    rng=np.random.default_rng([3440001,s])
    mx=0
    for i in range(TAPS[-1]):
        t=AGE+i
        x=torch.tensor(rng.normal(size=(1024,10)))
        y=(-x).argsort()[:,1]
        opt.zero_grad()
        opt.param_groups[0]['lr']=.01*min(1.,t/16384)*max(.01,.01**(t/524288))
        a=w[:,:16];r=w[:,16:272].reshape(2,16,16);o=w[:,272:].reshape(2,10,16)
        h=torch.zeros((2,1024,16),dtype=torch.float64)
        for xt in x.T:
            h=torch.relu(xt[:,None]*a[:,None]+h@r.transpose(1,2))
        u=h@o.transpose(1,2)
        loss=torch.nn.functional.cross_entropy(u.reshape(-1,10),y.repeat(2))*2
        loss.backward()
        opt.step()
        if i+1 in TAPS:
            obs=np.stack([w.detach().numpy(),opt.state[w]['exp_avg'].numpy(),opt.state[w]['exp_avg_sq'].numpy()],axis=1)
            goal=z[TAPS.index(i+1),j]
            m=np.max(abs(obs-goal));mx=max(mx,m)
            print('branch',s,j,i+1,'max',m,flush=True)
    return mx
def verify(pilot):
    t=process_time()
    sels=[(2304000,0)] if pilot else [(2304012,0),(2304027,1),(2304033,4),(2304045,5),(2304067,8),(2304095,11)]
    src=ROOT/'pilot' if pilot else D
    if not pilot:
        assert all((D/f'o{i}.npz').exists() for i in KEYS)
        all_t=[]
        for i in KEYS:
            y=np.load(D/f'o{i}.npz')['obs']
            f=load(i);e=f['site']
            np.testing.assert_array_equal(y[0],fork(f['state']))
            all_t.append(y[:,:,:,0,e])
        d=np.stack(all_t)
        sel=d[:,:,:,0]-d[:,:,:,1]
        print('direct targeting, original, 64,256,1024')
        for u in [0,4,5,6]:
            a=sel[:,u]
            print(TAPS[u],a.mean(0),np.count_nonzero(a[:,0]>a[:,1]),np.sum((a[:,1]-a[:,4]-a[:,5])**2)/np.sum(a[:,4]**2))
    for s,j in sels:
        y=np.load(src/(f'{s}.npz' if pilot else f'o{s}.npz'))['obs']
        m=replay(s,j,y)
        print(s,j,'max replay',m,'time',process_time()-t,flush=True)
if __name__=='__main__':verify('pilot' in sys.argv)
