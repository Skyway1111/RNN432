"""Control effective readout speed while preserving per-step shrinkage."""
import sys
import time

from train import Trainer, backward, vector
from controls import gpu, pack
from spec import A, CACHE, FIRST, HERE, PILOT, RATES, TIMES
from az.zoo import initialize
import numpy as np
import torch as th
from torch.nn.functional import cross_entropy

# Raw loss, raw output initial multiplier, raw output step multiplier.
DESIGN = {'T':('T',1,1),'K':('K',1,1),'Q':('Q',1,1),
          'R':('T',A,1),'I':('T',1,A),'H':('T',A,A),'Z':('K',A,A),'X':('Q',A,A)}
EXTRA = 'RIHZX'


def effective(z,y,loss):
    if loss=='T':
        return cross_entropy(z,y)
    target = th.nn.functional.one_hot(y,10).to(z)
    if loss=='K':
        return cross_entropy(A*z,A*target+.1*(1-A))/A**2
    return ((z-z.mean(1,True)).square().sum(1)/20-((target-.1)*z).sum(1)).mean()


def compare(mode,steps=32):
    loss,init,r = DESIGN[mode]
    def setup(body_scale,head_scale):
        model = initialize(PILOT).double()
        model[1].weight.detach().mul_(init/head_scale)
        ratio = r/head_scale
        opt = th.optim.AdamW([dict(params=model[0].parameters(),eps=1e-8/body_scale),
                             dict(params=model[1].parameters(),eps=1e-8/head_scale,weight_decay=.001/ratio)],
                             weight_decay=.001)
        return model,opt
    m,raw = setup(1,1)
    e,other = setup(A**2,A)
    rng = th.Generator().manual_seed(PILOT+1000000)
    error = np.zeros(3)
    for t in range(steps):
        x = th.randn(1024,10,generator=rng,dtype=th.float64)
        y = x.argsort(1)[:,-2]
        for model,opt,scale in ((m,raw,1),(e,other,A)):
            opt.zero_grad()
            opt.param_groups[0]['lr'] = float(RATES[0,t])
            opt.param_groups[1]['lr'] = float(RATES[0,t]*r/scale)
            z = model[1](model[0](x[...,None])[1][0])
            if scale==1:
                backward(z,y,loss)
            else:
                effective(z,y,loss).backward()
            opt.step()
        for i,(p,q) in enumerate(zip(m.parameters(),e.parameters())):
            diff = (p.detach() - q.detach()*(A if i==2 else 1)).abs().max().item()
            error[i] = max(error[i],diff)
            gscale = A if i==2 else A**2
            for name,k in [('exp_avg',1),('exp_avg_sq',2)]:
                th.testing.assert_close(raw.state[p][name],other.state[q][name]*gscale**k,atol=2e-13,rtol=1e-9)
    print('cpu effective AdamW',mode,'steps',steps,'max weight error',error)
    assert error.max()<2e-12


class RateTrainer(Trainer):
    def __init__(self):
        super().__init__()
        self.stock = self.opt
        self.head_lr = th.zeros_like(self.lr)
        self.slow = th.optim.AdamW([dict(params=self.net[0].parameters()),
                                    dict(params=self.net[1].parameters(),lr=self.head_lr,weight_decay=.001/A)],
                                   lr=self.lr,weight_decay=.001,fused=True,capturable=True)
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for mode in EXTRA[1:]:
                self.local(mode)
        th.cuda.current_stream().wait_stream(stream)
        for mode in EXTRA[1:]:
            self.graph[mode] = th.cuda.CUDAGraph()
            with th.cuda.graph(self.graph[mode]):
                self.local(mode)

    def local(self,mode):
        self.slow.zero_grad(set_to_none=True)
        self.lr.copy_(self.rates[0].gather(0,self.t))
        self.head_lr.copy_(self.lr*A)
        x = th.randn(1024,10,device='cuda')
        z = self.net[1](self.net[0](x[...,None])[1][0])
        backward(z,x.argsort(1)[:,-2],DESIGN[mode][0])
        self.x[mode],self.z[mode] = x,z.detach()
        self.slow.step()
        self.t.add_(1)

    def begin(self,mode,seed):
        self.opt = self.stock if mode=='R' else self.slow
        self.reset(seed)
        self.net[1].weight.detach().mul_(DESIGN[mode][1])
        return 'T' if mode=='R' else mode

    def train(self,seed,stop):
        grid = TIMES[TIMES<=stop]
        weights,peaks = [],[]
        for mode in EXTRA:
            active = self.begin(mode,seed)
            w,x,z = self.path(active,grid,{},False)
            if mode=='R':
                common = x
            else:
                assert np.isclose(self.head_lr.item(),self.lr.item()*A,rtol=1e-6)
            np.testing.assert_array_equal(common,x)
            weights.append(w)
            peaks.append(z)
        if seed>=FIRST:
            with np.load(CACHE/f'train{seed}.npz') as data:
                np.testing.assert_array_equal(data['probes'][:len(common)],common)
        return np.stack(weights),np.stack(peaks)


def pilot(tr):
    for mode in EXTRA:
        loss,init,r = DESIGN[mode]
        model = initialize(PILOT).cuda()
        model[1].weight.detach().mul_(init/A)
        opt = th.optim.AdamW([dict(params=model[0].parameters(),eps=1e-8/A**2),
                             dict(params=model[1].parameters(),eps=1e-8/A,weight_decay=.001*A/r)],
                             weight_decay=.001)
        th.cuda.manual_seed(PILOT+1000000)
        inputs,refs = [],[]
        for i in range(32):
            opt.param_groups[0]['lr'] = float(RATES[0,i])
            opt.param_groups[1]['lr'] = float(RATES[0,i]*r/A)
            x = th.randn(1024,10,device='cuda')
            opt.zero_grad()
            z = model[1](model[0](x[...,None])[1][0])
            effective(z,x.argsort(1)[:,-2],loss).backward()
            opt.step()
            inputs.append(x)
            row = vector(model)
            row[272:].mul_(A)
            refs.append(row)
        active = tr.begin(mode,PILOT)
        err = 0
        for i in range(32):
            tr.graph[active].replay()
            assert th.equal(tr.x[active],inputs[i])
            err = max(err,(vector(tr.net)-refs[i]).abs().max().item())
        print('effective eager vs raw graph',mode,'32 updates',err)
        assert err<2e-5
    now = time.monotonic()
    w,z = tr.train(PILOT+1,8192)
    print('Rate pilot through 8192 all five arms',time.monotonic()-now,'s, peaks',z.max(1))
    assert np.isfinite(w).all() and np.isfinite(z).all()


def report():
    from report import Panel,Pairs
    s = np.load(HERE/'scores.npz')
    main = Panel(s,s['scores'][0])
    data = np.load(HERE/'rates.npz')
    x = data['results']
    n = len(x)
    show = Pairs(n).show
    fields = list(data['fields'])
    print('Rate controls n',n,'seeds',data['seeds'][[0,-1]],'peak',data['peaks'].max((0,2)))
    print('arm time',*fields)
    for j,t in enumerate(data['checks']):
        for arm,row in zip(EXTRA,x[:,:,j].mean(0)):
            print(arm,t,*(f'{v:.6f}' for v in row))
        def get(a,f):
            if a in EXTRA:
                return x[:,EXTRA.index(a),j,fields.index(f)]
            return main(a,t,f)[16:16+n]
        if t==4096:
            for pair,op,target in [('RH','>',.06),('RI','>',.04),('HN','abs<',.02),('RT','abs<',.03),
                                   ('KZ','>',.04),('QX','>',.04)]:
                show(pair[0]+'-'+pair[1]+' acc 4096',get(pair[0],'acc')-get(pair[1],'acc'),op,target)
        if t==8192:
            show('R-K R9 8192',get('R','R9')-get('K','R9'),'>',.04)
        for f in ['acc','R7','R9','order','tuned','flip']:
            for a,b in ('RH','IH','RT','HN','KZ','QX','ZH','XH','KR','QT','ZT'):
                show(f'{a}-{b} {f} {t}',get(a,f)-get(b,f))


if __name__=='__main__':
    op = sys.argv[1]
    if op=='check':
        for mode in DESIGN:
            compare(mode)
    elif op=='report':
        report()
    elif op=='pack':
        pack('rates',EXTRA,FIRST+16,int(sys.argv[2]))
    else:
        gpu('rates',RateTrainer,pilot)
