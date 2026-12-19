"""Stock ARC prefixes. Switch the label gradient by use or by shared coordinate."""
from math import sqrt
from time import process_time
import sys

import numpy as np
import torch as th
from torch.nn.functional import cross_entropy
from az.zoo import flat, initialize, training, update
from spec import ARMS, BATCH, H_MASKS, PATHS, R, STEPS, T0, load, rate, save

th.set_num_threads(1)
th.set_num_interop_threads(1)
assert not th.cuda.is_available()


def sample(seed,offset):
    return th.Generator().manual_seed(int(seed)+offset*1000000)


def pair(x):
    order = x.argsort(-1)
    y = order[:, -2]
    last=x[:,9:]
    second=x.gather(1,order[:,-2:-1])
    pos=th.where(last>second,order[:,-3:-1],order[:,-2:])
    s,m=x.gather(1,pos).split(1,dim=1)
    h=th.erfc(m*(1/sqrt(2)))
    l=th.erfc(s*(-1/sqrt(2)))
    p=th.where(last==second,0.,h/(h+l))
    t=th.zeros_like(x).scatter_(1,pos,th.cat((1-p,p),dim=1))
    return y,t


def grads(net,x,arm,masks=None,scale=None):
    net.zero_grad(set_to_none=True)
    states, last = net[0](x[...,None])
    z = net[1](last[0])
    if arm == 7:
        cross_entropy(z,x.argsort(-1)[:,-2]).backward()
        return
    y, t = pair(x)
    native = arm >= 8 or arm & 4
    y0 = y if native else t
    delta = -t
    delta[th.arange(len(x)),y] += 1
    delta /= len(x)
    wi,r,o = net.parameters()
    if arm >= 8:
        force = th.autograd.grad(z,r,delta,retain_graph=True)[0]
    cross_entropy(z,y0).backward()
    with th.no_grad():
        if arm >= 8:
            ids = masks[arm-8]
            add = force * ids
            lengths = th.linalg.vector_norm((force * scale) * masks[:2],dim=(1,2))
            norm = th.linalg.vector_norm(add*scale)
            if arm >= 8+len(masks)-2:
                add *= lengths.min()/norm if norm>0 else 0
            r.grad.add_(add)
            return th.stack((th.linalg.vector_norm(add),th.linalg.vector_norm(add*scale)))
        # The native computational graph already supplied the earlier uses.
        if bool(native) != bool(arm & 2):
            local = (delta @ o)*(last[0]>0)
            sign = 1 if native else -1
            wi.grad.addmm_(local.T,x[:,-1:],alpha=sign)
            r.grad.addmm_(local.T,states[:,-2],alpha=sign)
        if bool(native) != bool(arm & 1):
            o.grad.addmm_(delta.T,last[0],alpha=1 if native else -1)


def capture(state):
    net,opt,sched = state
    t = sched.last_epoch
    assert opt.param_groups[0]['lr']==rate(t)
    assert all(opt.state[p]['step'].item()==t for p in net.parameters())
    def vec(key):
        return np.concatenate([opt.state[p][key].numpy().ravel() for p in net.parameters()])
    return np.stack((flat(net).astype('f'),vec('exp_avg'),vec('exp_avg_sq')))


def resume(seed,row,t=T0):
    state = training(initialize(int(seed)))
    net,opt,sched = state
    sched.last_epoch = int(t)
    opt.param_groups[0]['lr'] = rate(t)
    i=0
    for p in net.parameters():
        w,m,v = th.from_numpy(row[:,i:i+p.numel()].copy()).reshape(3,*p.shape)
        p.detach().copy_(w)
        opt.state[p] = dict(step=th.tensor(float(t)),exp_avg=m,exp_avg_sq=v)
        i+=p.numel()
    np.testing.assert_array_equal(capture(state),row)
    return state


def prefix(seed,check=False,end=T0):
    state = training(initialize(seed))
    rng = sample(seed,1)
    init = flat(state[0]).astype('f')
    prev = []
    for i in range(end):
        x = th.randn(BATCH,10,generator=rng)
        update(state,x,x.argsort(-1)[:,-2])
        if i+1 in (end//2,end-256,end-32):
            prev.append(flat(state[0]).astype('f'))
    row = capture(state)
    assert np.isfinite(row).all()
    return save('fork',seed,check,row=row,init=init,prev=np.stack(prev))


def suffix(seed,check=False,end=2048,extra=False):
    row = load('fork',seed)['row']
    names = H_MASKS if extra else ARMS
    source = 'hpred' if extra else 'pred'
    masks = th.from_numpy(load(source,seed)['masks'].reshape(-1,16,16))
    scale = 1/(th.from_numpy(row[2,R].reshape(16,16)/(1-.999**T0)).sqrt()+1e-8)
    times = STEPS[STEPS<=end]
    w = np.full((len(names),len(times),432),np.nan,dtype='f')
    probe = np.full((*w.shape[:2],10),np.nan,dtype='f')
    dose = np.zeros((len(masks),len(times),2))
    for j,name in enumerate(names):
        rep = name.startswith('repeat')
        state = resume(seed,row)
        net,opt,sched = state
        rng = sample(seed,3 if rep else 2)
        arm = 8+j if extra else PATHS.index(name[-1]) if rep else j
        total = th.zeros(2,dtype=th.float64)
        k=0
        for i in range(end if j<len(PATHS) else min(256,end)):
            x = th.randn(BATCH,10,generator=rng)
            s = grads(net,x,arm,masks,scale)
            if s is not None:
                total.add_(s)
            opt.step()
            sched.step()
            if i+1==times[k]:
                w[j,k] = flat(net)
                probe[j,k] = x[0]
                if s is not None:
                    dose[arm-8,k] = total.numpy()
                k+=1
        assert sched.last_epoch==T0+i+1 and opt.param_groups[0]['lr']==rate(T0+i+1)
        assert np.isfinite(w[j,:k]).all() and np.isnan(w[j,k:]).all()
        np.testing.assert_array_equal(probe[j,:k],probe[-2 if rep else 0,:k])
    return save('hout' if extra else 'out',seed,check,w=w,dose=dose,probe=probe)


def main():
    cmd,first,count,*args = sys.argv[1:]
    run = prefix if cmd.startswith('prefix') else suffix
    if cmd.startswith('hsuffix'):
        args=['64','1']
    for seed in range(int(first),int(first)+int(count)):
        start = process_time()
        h = run(seed,cmd.endswith('-replay'),*map(int,args))
        print(cmd,seed,h,'CPU',round(process_time()-start,4),flush=True)


if __name__=='__main__':
    main()
