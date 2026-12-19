"""Post-permutation development at common batch history and frozen schedule."""
from cube import *
from assign_train import restore,zoo,torch
from carrier_scale import integrate
from experiments.gate_jumps import update
from az import jumps

def run(s,age,rngseed,times):
    nt,npairs,w=s.shape;assert (npairs,w)==(3,432)
    nets=[zoo.training(zoo.initialize(0)) for i in range(nt)]
    for model,q in zip(nets,s):restore(model,q.astype('f'),age)
    rng=torch.Generator().manual_seed(rngseed)
    path=[]
    for j in range(1,times[-1]+1):
        x=torch.randn(1024,10,generator=rng);y=x.sort(1).indices[:,-2]
        for states in nets:zoo.update(states,x,y)
        if j in times:path.append(np.stack([zoo.snapshot(states) for states in nets]))
    return np.stack(path)
def forecast(s,age,times,block=2):
    return np.stack([integrate(q,age,np.ones(432),list(age+np.array(times)),every=block) for q in s],axis=1)
def test():
    x=gate_memory.gaussian(884800,512)
    for t in (1024,4096,8192):
        u=read(865000,t);q=choose(u,x);P=design(q)
        s=u[:,P].transpose(1,0,2)
        assert np.isfinite(s).all()
        np.testing.assert_array_equal(trans(u,q,1),s[1])
        Ws=[field.unpack(row[0],16,10) for row in s]
        prob=np.stack([field.states(w,x)[1] for w in Ws])
        np.testing.assert_allclose(prob,prob[::-1],atol=2e-12,rtol=1e-10)
        # Full permutation and inverse evaluated explicitly.
        times=[2,16]
        pre=forecast(s,t,times)
        np.testing.assert_allclose(pre,pre[:,::-1][:,:,P[-1]],atol=2e-9)
        post=run(s,t,884810,times)
        print(t,'maximum full conjugacy residual in two stock updates',abs(post[0]-post[0,::-1][:,:,P[-1]]).max())
        assert abs(post[0]-post[0,::-1][:,:,P[-1]]).max()<1.e-4
    print('preflight complete')
def fast(n):
    x=gate_memory.gaussian(884800,1024)
    tic=process_time()
    for i in range(n):
        for t in (1024,4096,8192):
            path=out/f'pilot_{i}_{t}.npz'
            if path.exists():continue
            u=read(865000+i,t);q=choose(u,x);P=design(q)
            states=u[:,P[:16]].transpose(1,0,2)
            taps=[32,128,512,1024]
            pre=forecast(states,t,taps)
            post=run(states,t,884820+3*i+(1024,4096,8192).index(t),taps)
            np.savez_compressed(path,q=q,start=states,taps=taps,pre=pre,post=post)
            print('done',i,t,process_time()-tic,flush=True)
def analyse(n):
    x=gate_memory.gaussian(884801,512)
    for t in (1024,4096,8192):
        allw=[]
        for i in range(n):
            f=np.load(out/f'pilot_{i}_{t}.npz')
            q=f['q'];P=design(q)[-1]
            p=np.concatenate([f['start'][None,:,0],f['pre'],f['post'][:,:,0]])
            s=np.stack([np.stack([readouts(w,x) for w in batch]) for batch in p])
            s=np.concatenate([s,s[:,::-1][:,:,:,P[:16]]],1)
            allw.append(orientation(s,q))
        d=np.stack(allw)
        print('time',t,'start, steps',f['taps'])
        for j,name in enumerate(['lev','increment','pulse','veto','input','self','prob']):
            z=d[:,:,:,j]
            E=z@basis()/32
            print('quantity',name,'N, A, I, C, D, O')
            print(np.c_[z[:,:,0].mean(0),E[:,:,[1,2,4,8,16]].mean(0)].round(3))
            print('changed projection N from start and end forecast',((z[:,5:]!=z[:,0:1]).mean((0,2))).round(3),((z[:,5:]!=z[:,1:5]).mean((0,2))).round(3))
if __name__=='__main__':
    if sys.argv[1]=='check':test()
    elif sys.argv[1]=='pilot':fast(int(sys.argv[2]))
    else:analyse(int(sys.argv[2]))
