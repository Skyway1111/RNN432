"""Factorial confidence feedback by layer. KL routes K through h and L through the readout."""
import sys
import time

from train import Trainer, backward, vector
from controls import gpu, pack
from spec import A, CACHE, FIRST, HERE, PILOT, RATES, TIMES
from az.zoo import initialize
import numpy as np
import torch as th

SPLIT = ('LL','LK','KL','KK')
GRID = TIMES[TIMES<=8192]
CHECKS = (1024,2048,4096,8192)


def intervene(net,x,y,mode):
    h = net[0](x[...,None])[1][0]
    with th.no_grad():
        z = net[1](h)
        p = z.softmax(1)
        one = th.zeros_like(p).scatter_(1,y[:,None],1.)
        v = {'K':(p-(A*one+.1*(1-A)))/len(x),'L':A*(p-one)/len(x)}
        net[1].weight.grad = v[mode[1]].T @ h
        delta = v[mode[0]] @ net[1].weight
    h.backward(delta)
    return z


def separate(net,x,y,mode):
    h = net[0](x[...,None])[1][0]
    backward(net[1](h.detach()),y,mode[1])
    backward(h@net[1].weight.detach().T,y,mode[0])


def check():
    x = th.randn(1024,10,dtype=th.float64,generator=th.Generator().manual_seed(PILOT))
    y = x.argsort(1)[:,-2]
    net = initialize(PILOT).double()
    grads = {}
    for mode in SPLIT:
        def run(f):
            net.zero_grad()
            f(net,x,y,mode)
            return th.nn.utils.parameters_to_vector([v.grad for v in net.parameters()])
        g,h = run(intervene),run(separate)
        th.testing.assert_close(g,h,rtol=0,atol=1e-14)
        grads[mode]=g
        print(mode,'VJP vs separate stopped CE losses',float(abs(g-h).max()))
    th.testing.assert_close(grads['LK']+grads['KL'],grads['KK']+grads['LL'])
    assert not th.equal(grads['KK'],grads['LL'])


class Partition(Trainer):
    def __init__(self):
        super().__init__()
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for mode in SPLIT:
                self.local(mode)
        th.cuda.current_stream().wait_stream(stream)
        for mode in SPLIT:
            self.graph[mode] = th.cuda.CUDAGraph()
            with th.cuda.graph(self.graph[mode]):
                self.local(mode)

    def local(self,mode):
        self.lr.copy_(self.rates[0].gather(0,self.t))
        self.opt.zero_grad(set_to_none=True)
        x = th.randn(1024,10,device='cuda')
        self.x[mode] = x
        self.z[mode] = intervene(self.net,x,x.argsort(1)[:,-2],mode)
        self.opt.step()
        self.t.add_(1)

    def train(self,seed):
        weights,peaks = [],[]
        for mode in SPLIT:
            self.reset(seed)
            w,x,z = self.path(mode,GRID,{},False)
            if mode=='LL':
                common = x
            np.testing.assert_array_equal(common,x)
            weights.append(w)
            peaks.append(z)
        if seed>=FIRST:
            with np.load(CACHE/f'train{seed}.npz') as original:
                np.testing.assert_array_equal(original['probes'][:len(common)],common)
        w,peak = np.stack(weights),np.stack(peaks)
        if not (np.isfinite(w).all() and np.isfinite(peak).all()):
            print('NONFINITE',seed,np.argwhere(~np.isfinite(peak)))
        return w,peak


def pilot(tr):
    for mode in SPLIT:
        net = initialize(PILOT).cuda()
        opt = th.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001)
        sch = th.optim.lr_scheduler.LambdaLR(opt,lambda t:min(1,t/16384)*max(.01,.01**(2*t/2**20)))
        th.cuda.manual_seed(PILOT+1000000)
        inputs,ref = [],[]
        for i in range(32):
            x = th.randn(1024,10,device='cuda')
            opt.zero_grad()
            separate(net,x,x.argsort(1)[:,-2],mode)
            assert np.float32(opt.param_groups[0]['lr'])==np.float32(RATES[0,i])
            opt.step()
            sch.step()
            inputs.append(x)
            ref.append(vector(net))
        tr.reset(PILOT)
        err=0
        for i in range(32):
            tr.graph[mode].replay()
            assert th.equal(inputs[i],tr.x[mode])
            err=max(err,abs(vector(tr.net)-ref[i]).max().item())
        print('Split',mode,'32 step pilot max delta',err)
        assert err<2e-5
    t = time.monotonic()
    w,peak = tr.train(PILOT+1)
    print('Through 8192 pilot wall',time.monotonic()-t,'peak logits',peak.max(1))
    assert np.isfinite(w).all()


def report(path):
    from report import Pairs,Panel
    s = np.load(path/'scores.npz')
    main = Panel(s,s['scores'][0])
    data = np.load(path/'split.npz')
    vals = data['results']
    n = len(vals)
    show = Pairs(n).show
    fields = list(data['fields'])
    print('Split adjoints LL,LK,KL,KK: RNN first, readout second.',n,'paired starts')
    print('Mean time courses. Peak |logit| max by arm',data['peaks'].max((0,2)))
    print('arm step',*fields)
    for j,step in enumerate(CHECKS):
        for arm,group in zip(SPLIT,vals[:,:,j].mean(0)):
            print(arm,step,*(f'{x:.6f}' for x in group))
        for f in ['acc','R7','R9','ce','order','flip','Wh','Wo','hRMS']:
            ll,lk,kl,kk = vals[:,:,j,fields.index(f)].T
            for name,row in [('KL-LK',kl-lk),('KK-LL',kk-ll),('KL-LL',kl-ll),('LK-LL',lk-ll),
                             ('KK-KL-LK+LL',kk-kl-lk+ll)]:
                show(f'{name} {f} {step}',row)
            if f in ('acc','R7','R9'):
                show(f'LL-L {f} {step}',ll-main('L',step,f)[:n])
                show(f'KK-K {f} {step}',kk-main('K',step,f)[:n])


if __name__=='__main__':
    op = sys.argv[1]
    if op=='check':
        check()
    elif op=='pack':
        pack('split',SPLIT,FIRST,int(sys.argv[2]))
    elif op=='report':
        report(HERE)
    else:
        assert op in ('pilot','train')
        gpu('split',Partition,pilot)
