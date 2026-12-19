"""N with the same length of preconditioned supervision removed from B, L or O."""
from time import process_time
import sys

import numpy as np
import torch as th
from torch.nn.functional import cross_entropy
from az.zoo import flat
from spec import BATCH,FIRST,STEPS,T0,load,save
from train import pair,resume,sample


def grad(net,x,part,scales):
    net.zero_grad(set_to_none=True)
    states,last=net[0](x[...,None])
    z=net[1](last[0])
    y,t=pair(x)
    d=-t
    d[th.arange(len(x)),y]+=1
    d/=len(x)
    wi,r,o=net.parameters()
    dw,dr,do=th.autograd.grad(z,(wi,r,o),d,retain_graph=True)
    cross_entropy(z,y).backward()
    with th.no_grad():
        a=(d@o)*(last[0]>0)
        wlast,rlast=a.T@x[:,9:],a.T@states[:,8]
        parts=((dw-wlast,dr-rlast,None),(wlast,rlast,None),(None,None,do))
        lengths=th.stack([sum(((g*s)**2).sum() for g,s in zip(row,scales) if g is not None).sqrt()
                          for row in parts])
        floor=lengths.min()
        alpha=floor/lengths[part] if lengths[part]>0 else floor
        for p,g in zip(net.parameters(),parts[part]):
            if g is not None:
                p.grad.add_(g*alpha)
        return th.stack([alpha,floor,lengths[part]])


def scale(net,seed):
    pre=th.tensor(load('pred',seed)['pre'],dtype=next(net.parameters()).dtype)
    return [v.reshape(p.shape) for v,p in zip(pre.split([16,256,160]),net.parameters())]


def check():
    from train import grads
    seed=972980
    net,*_=resume(seed,load('fork',seed)['row'])
    net.double()
    pre=scale(net,seed)
    x=th.randn(BATCH,10,generator=sample(seed,2)).double()
    def vector():
        return th.cat([p.grad.flatten() for p in net.parameters()])
    grads(net,x,7)
    n=vector()
    for i,k in enumerate((3,5,6)):
        grads(net,x,k)
        target=vector()
        a,floor,length=grad(net,x,i,pre)
        d=vector()-n
        err=(d-a*(target-n)).abs().max().item()
        p=th.cat([s.flatten() for s in pre])
        print('Matched correction',i,'max interpolation error',err,'norm',floor.item())
        assert err<1e-12 and abs(floor-(p*d).norm())<1e-12


def run(seed,end,check=False):
    wp=load('fork',seed)['row']
    times=STEPS[STEPS<=end]
    w=np.empty((3,len(times),432),dtype='f')
    probes=np.empty((3,len(times),10),dtype='f')
    dose=np.empty((3,len(times),3))
    for i in range(3):
        net,opt,sch=resume(seed,wp)
        pre=scale(net,seed)
        rng=sample(seed,2)
        k=0
        added=th.zeros(3,dtype=th.double)
        for step in range(end):
            x=th.randn(BATCH,10,generator=rng)
            added+=grad(net,x,i,pre)
            opt.step()
            sch.step()
            if step+1==times[k]:
                w[i,k]=flat(net)
                probes[i,k]=x[0]
                dose[i,k]=added.numpy()
                k+=1
        assert sch.last_epoch==T0+end
    assert np.isfinite(w).all()
    np.testing.assert_array_equal(probes,load('out',seed)['probe'][:3,:len(times)])
    np.testing.assert_array_equal(dose[:,0,1],np.repeat(dose[0,0,1],3))
    return save('dose',seed,check,w=w,probe=probes,dose=dose)


def summary(o,s,d):
    import report
    from measure import FIELDS
    from report import matrix,line
    n=len(o['w'])
    rng=np.random.default_rng(973124)
    report.DRAWS=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)])/n
    print('\nMatched removal from N. Same P-weighted length on any common batch and state.')
    for k in dict.fromkeys([4,o['w'].shape[2]-1]):
        t=STEPS[k]
        print('Time, path, mean fraction removed, summed P length removed, summed full P length')
        for j,key in enumerate('BLO'):
            a=o['dose'][:,j,k].mean(0)
            print(t,key,matrix([a[0]/t,*a[1:]]))
        for key in ['D','H','L','R10','Pair','CE','acc','R9']:
            z=s['scores'][:,:,k,:,FIELDS.index(key)].mean(-1)
            full=z[:,7:8]-z[:,[3,5,6]]
            dosed=z[:,7:8]-d['scores'][:,:,k,:,FIELDS.index(key)].mean(-1)
            print(t,key,'N minus full removal',matrix(full.mean(0)),'vs matched',matrix(dosed.mean(0)))
            for i,name in enumerate('BLO'):
                line(f'{key} +{t} matched {name}',dosed[:,i])
            line(f'{key} +{t} matched B−L',dosed[:,0]-dosed[:,1])


if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='check':
        check()
    elif cmd=='summary':
        from archive import gather,validate
        if args:
            records=[{k:np.stack([v,v]) for k,v in load(stage,972980).items()}
                     for stage in ('dose','score','dscore')]
        else:
            records=[gather(stage) for stage in ('dose','score','dscore')]
        validate('dscore',records[2])
        summary(*records)
    else:
        first,count,*args=args
        for seed in range(int(first),int(first)+int(count)):
            start=process_time()
            if cmd=='score':
                from measure import score
                _,s=score(load('dose',seed)['w'],load('fork',seed)['row'][0],seed<FIRST)
                h=save('dscore',seed,'--check' in args,scores=s)
            else:
                h=run(seed,int(args[0]),'--check' in args)
            print(cmd,seed,h,'CPU',round(process_time()-start,4),flush=True)
