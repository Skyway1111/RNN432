"""Post-hoc loss-scale crossover at the common K checkpoint."""
import sys
import time

import numpy as np
import torch as th
from torch.nn.functional import cross_entropy

from az.zoo import initialize
from controls import gpu,pack
from spec import A, CACHE, FIRST, HERE, PILOT, RATES, TIMES
from train import Trainer,vector

ARMS = ('KLhard','V')
CUT = 4096
LEFT = TIMES[TIMES<=CUT]
RIGHT = TIMES[(TIMES>=CUT)&(TIMES<=8192)]


def high(z,y):
    return cross_entropy(z,y,label_smoothing=1-A)/A


def check():
    gen = th.Generator().manual_seed(PILOT)
    x = th.randn(1024,10,generator=gen,dtype=th.float64)
    z = th.randn(1024,10,generator=gen,dtype=th.float64,requires_grad=True)
    y = x.argsort(1)[:,-2]
    g, = th.autograd.grad(high(z,y),z)
    target = A*th.nn.functional.one_hot(y,10).double()+.1*(1-A)
    th.testing.assert_close(g*len(y),(z.softmax(1)-target)/A,atol=1e-14,rtol=0)
    print('Switch K/a adjoint checked on 1024 rows')


class Switch(Trainer):
    def __init__(self):
        super().__init__()
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            self.scaled()
        th.cuda.current_stream().wait_stream(stream)
        self.graph['V'] = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph['V']):
            self.scaled()

    def scaled(self):
        self.lr.copy_(self.rates[0].gather(0,self.t))
        self.opt.zero_grad(set_to_none=True)
        x = th.randn(1024,10,device='cuda')
        z = self.net[1](self.net[0](x[...,None])[1][0])
        high(z,x.argsort(1)[:,-2]).backward()
        self.x['V'],self.z['V'] = x,z.detach()
        self.opt.step()
        self.t.add_(1)

    def train(self,seed):
        self.reset(seed)
        fork = {('K',CUT):None}
        base = self.path('K',LEFT,fork)
        def tail(mode):
            self.restore(fork['K',CUT])
            w,x,z = self.path(mode,RIGHT,{},False)
            np.testing.assert_array_equal(w[0],base[0][-1])
            return np.vstack([base[0][:-1],w]),np.concatenate([base[1],x]),np.r_[base[2],z]
        low,high = tail('L'),tail('V')
        np.testing.assert_array_equal(low[1],high[1])
        if seed>=FIRST:
            with np.load(CACHE/f'train{seed}.npz') as old:
                np.testing.assert_array_equal(old['K'][:len(LEFT)],base[0])
                np.testing.assert_array_equal(old['probes'][:len(low[1])],low[1])
                if seed==FIRST:
                    for mode,arm in [('N','P'),('K','K')]:
                        np.testing.assert_array_equal(tail(mode)[0],old[arm][:len(low[0])])
                    print('K and P forks reproduce all original weights exactly')
        return np.stack([low[0],high[0]]),np.stack([low[2],high[2]])


def pilot(tr):
    model = initialize(PILOT).cuda()
    opt = th.optim.AdamW(model.parameters(),weight_decay=.001)
    th.cuda.manual_seed(PILOT+1000000)
    inputs,refs = [],[]
    for i in range(32):
        opt.param_groups[0]['lr'] = float(RATES[0,i])
        x = th.randn(1024,10,device='cuda')
        y = x.argsort(1)[:,-2]
        opt.zero_grad()
        z = model[1](model[0](x[...,None])[1][0])
        q = A*th.nn.functional.one_hot(y,10)+.1*(1-A)
        (cross_entropy(z,q)/A).backward()
        opt.step()
        inputs.append(x)
        refs.append(vector(model))
    tr.reset(PILOT)
    err = 0
    for x,row in zip(inputs,refs):
        tr.graph['V'].replay()
        assert th.equal(tr.x['V'],x)
        err = max(err,abs(vector(tr.net)-row).max().item())
    print('K/a eager vs graph, 32 steps max delta',err)
    assert err<2e-5
    now = time.monotonic()
    w,z = tr.train(PILOT+1)
    print('Switch pilot through 8192',time.monotonic()-now,'s peaks',z.max(1))
    assert np.isfinite(w).all() and np.isfinite(z).all()


def report():
    from report import Panel,Pairs
    s = np.load(HERE/'scores.npz')
    main = Panel(s,s['scores'][0])
    v = np.load(HERE/'switch.npz')
    n = len(v['seeds'])
    np.testing.assert_array_equal(s['seeds'][:n],v['seeds'])
    show = Pairs(n).show
    x = v['results']
    fields = list(v['fields'])
    print('Post-hoc K switch at 4096. KLhard=K to L. V=K to K/a. Peak logits',v['peaks'].max((0,2)))
    print('arm time',*fields)
    for j,t in enumerate(v['checks']):
        for arm,row in zip(ARMS,x[:,:,j].mean(0)):
            print(arm,t,*(f'{q:.7f}' for q in row))
        for field in ['acc','R7','R9','order','ce','tuned']:
            l,high = x[:,:,j,fields.index(field)].T
            k,p = (main(a,t,field)[:n] for a in 'KP')
            for pair,row in [('KLhard-K',l-k),('P-V',p-high),('V-K',high-k),('P-KLhard',p-l)]:
                test = ()
                if t==8192:
                    if pair in ('KLhard-K','P-V') and field in ('acc','R9'):
                        test = ('>',.06 if field=='acc' else .10)
                    if pair in ('V-K','P-KLhard') and field=='acc':
                        test = ('abs<',.02)
                show(f'{pair} {field} {t}',row,*test)


if __name__=='__main__':
    op = sys.argv[1]
    if op=='check':
        check()
    elif op=='pack':
        pack('switch',ARMS,FIRST,int(sys.argv[2]),steps=(5120,6144,8192))
    elif op=='report':
        report()
    else:
        assert op in ('pilot','train')
        gpu('switch',Switch,pilot)
