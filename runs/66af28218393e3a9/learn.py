"""Matched ordinary AdamW trajectories, including changes only to selected pair signals."""
import os
import sys
from time import process_time

import numpy as np
import torch as th
import torch.nn.functional as F

from az.zoo import initialize
from adjoint import gradients
from task import BATCH, CELLS, EXTRA, HARD, MAIN, PAIR, START, STOPS, TMP, targets


def setup():
    th.set_num_threads(1)
    th.set_num_interop_threads(1)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert th.get_default_dtype() == th.float32
    assert th.get_num_threads() == th.get_num_interop_threads() == 1


def rate(d, t):
    return .04/np.sqrt(d)*(min(1.,t/16384)*max(.01,.01**(2*t/2**20)))


def tensor_targets(x, counts):
    return {k:th.from_numpy(np.ascontiguousarray(v)).float() if v.ndim==2 else
            th.from_numpy(np.ascontiguousarray(v)) for k,v in targets(x.numpy(),counts).items()}


def logits(net,x):
    return net[1](net[0](x.unsqueeze(-1))[1][0])


class Group:
    """Shared scalar clock, disjoint storage. The optimizer acts elementwise."""

    def __init__(self,d,n,seed,arms):
        self.nets = {k:initialize(seed,(d,n)) for k in arms}
        params = [p for net in self.nets.values() for p in net.parameters()]
        self.w = th.nn.Parameter(th.nn.utils.parameters_to_vector(params).detach().view(len(arms),-1))
        th.nn.utils.vector_to_parameters(self.w.view(-1),params)
        self.w.grad = th.zeros_like(self.w)
        for p,g in zip(params,self.w.grad.view(-1).split([p.numel() for p in params])):
            p.grad = g.view_as(p)
        self.opt = th.optim.AdamW([self.w],lr=.04/np.sqrt(d),weight_decay=.001)
        assert th.all(self.w == self.w[0])
        self.matched = 'u' in arms
        self.direct = 'R' in arms and os.environ.get('STOCK','0')=='0'

    def autograd(self,x,q,fresh):
        self.w.grad.zero_()
        edits = []
        for arm,net in self.nets.items():
            z = logits(net, fresh if arm=='R' else x)
            if arm in PAIR:
                z.backward(-q[arm]/len(x))
            elif arm in 'uv':
                delta = -q['fl'[arm=='v']].clone()
                delta.scatter_add_(1,q['N'][:,None],th.ones(len(x),1))
                edit = th.autograd.grad(z,tuple(net.parameters()),delta/len(x),retain_graph=True)
                edits.append(th.nn.utils.parameters_to_vector(edit))
                F.cross_entropy(z,q['N']).backward()
            else:
                F.cross_entropy(z,q[arm]).backward()
        return edits

    def update(self,x,q,fresh,lr):
        edits = gradients(self,x,q,fresh) if self.direct else self.autograd(x,q,fresh)
        ratio = None
        if self.matched:
            edits = th.stack(edits)
            norms = edits.norm(dim=1)
            scale = norms.min()/norms.clamp_min(1e-30)
            edits.mul_(scale[:,None])
            self.w.grad[-2:].add_(edits)
            ratio = th.cat([norms,scale,edits.norm(dim=1)]).numpy()
        self.opt.param_groups[0]['lr'] = lr
        self.opt.step()
        return ratio

    def snapshot(self,t):
        state = self.opt.state[self.w]
        assert state['step'].item() == t
        m = state['exp_avg']/(1-.9**t)
        v = (state['exp_avg_sq']/(1-.999**t)).sqrt()
        return th.stack([self.w.detach(),-self.w.grad,-m/(v+1e-8)]).numpy()


def train(d,n,seed,arms,stop=512):
    rng, rep = (th.Generator().manual_seed(seed+i*1000000) for i in (1,2))
    g = Group(d,n,seed,arms)
    initial = g.w[0].detach().numpy().copy()
    counts = np.zeros(8,np.int64)
    snaps, scale = [], []
    for t in range(stop):
        x = th.randn(BATCH,n,generator=rng)
        q = tensor_targets(x,counts)
        fresh = None
        if 'R' in arms:
            fresh = th.randn(BATCH,n,generator=rep)
            q['R'] = fresh.sort(stable=True).indices[:,-2]
        diagnostic = g.update(x,q,fresh,rate(d,t))
        if diagnostic is not None:
            scale.append(diagnostic)
        if t+1 in (1,*STOPS):
            snaps.append(g.snapshot(t+1))
    result = dict(initial=initial,snap=np.stack(snaps),counts=counts,scale=np.asarray(scale))
    assert all(np.isfinite(v).all() for v in result.values())
    if scale:
        np.testing.assert_allclose(result['scale'][:,4],result['scale'][:,5],rtol=5e-6)
    np.testing.assert_array_equal(result['snap'][0,0],np.tile(initial,(len(arms),1)))
    return result


def main():
    setup()
    mode, extra, start, count, steps = sys.argv[1:]
    arms = MAIN + (EXTRA if extra=='all' else '' if extra=='none' else extra)
    assert 'u' not in arms or arms.endswith('uv')
    assert mode in ['pilot','train','replay']
    if mode=='pilot':
        assert int(start)>=1689000
    else:
        assert int(steps)==512 and START<=int(start)<START+40
    print(mode, arms, 'threads',th.get_num_threads(),th.get_num_interop_threads(),
          'torch',th.__version__,flush=True)
    for seed in range(int(start),int(start)+int(count)):
        total = process_time()
        for d,n in CELLS:
            begin = process_time()
            out = train(d,n,seed,arms,int(steps))
            dst = TMP/f'train-{seed}-{d}-{n}.npz'
            if mode=='train':
                np.savez(dst,**out)
            elif mode=='replay':
                with np.load(dst) as stored:
                    for k,v in out.items():
                        np.testing.assert_array_equal(stored[k],v)
            if mode=='pilot':
                print('pilot',seed,d,n,steps,'cpu_s',round(process_time()-begin,4), flush=True)
        print(mode,seed,len(CELLS),'cells',len(arms),'arms','cpu_s',round(process_time()-total,4),flush=True)


if __name__=='__main__':
    main()
