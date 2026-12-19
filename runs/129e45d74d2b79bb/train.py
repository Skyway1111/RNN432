"""Stock ARC training with a second, non-updating Adam history on the same trajectory."""
import os
import resource
import sys
import time
from math import sqrt

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch as th
from torch.nn.functional import cross_entropy

from az.zoo import checkpoint, flat, initialize
from spec import (ARC, BASE, CACHE, END, FIRST, INDEX, KEYS, NORMS, PILOT,
                  RATES, SHADOW, SHORT, SOURCES, STEPS, digest, initial)


def projected(x, order):
    # A new maximum drops the old candidate indices by one place.
    last = x[:, 9:]
    second = x.gather(1, order[:, -2:-1])
    pos = th.where(last > second, order[:, -3:-1], order[:, -2:])
    vals = x.gather(1, pos)
    h = th.erfc(vals[:, 1:] / sqrt(2))
    l = th.erfc(-vals[:, :1] / sqrt(2))
    p = th.where(last != second, h/(h+l), 0.)
    return th.zeros_like(x).scatter_(1, pos, th.cat((1-p,p),1))


def reference(x):
    from scipy.special import ndtr
    rows = np.arange(len(x))
    b,a = x[:,:9].argsort(1)[:,-2:].T
    h,l = ndtr(-x[rows,a]),ndtr(x[rows,b])
    target = np.zeros_like(x)
    target[rows,a],target[rows,b] = h/(h+l), l/(h+l)
    middle = (x[rows,b] <= x[:,9]) & (x[:,9] <= x[rows,a])
    target[middle] = np.eye(10)[x[middle].argsort(1)[:,-2]]
    return target


def check():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    for seed in range(5):
        np.testing.assert_array_equal(flat(initialize(seed)),np.concatenate([x.ravel() for x in checkpoint(seed,0)]))
    rates = [.01*(min(1,t/16384)*max(.01**(2*t/2**20),.01)) for t in range(2*BASE)]
    np.testing.assert_array_equal(ARC, np.array(rates,'f'))
    np.testing.assert_array_equal(RATES['W'][::-1],RATES['E'][:SHORT])
    assert abs(RATES['D'].sum(dtype=float)-RATES['E'].sum(dtype=float)) < 1e-6
    rng = np.random.default_rng(PILOT)
    x = rng.normal(size=(16384,10))
    q = projected(th.from_numpy(x),th.from_numpy(x.argsort(1))).numpy()
    np.testing.assert_allclose(q,reference(x),atol=2e-15,rtol=0)
    np.testing.assert_allclose(q.sum(1),1,atol=2e-15,rtol=0)
    assert len(INDEX)==len(KEYS) and all(end<=len(RATES[a[1]]) for a,end in END.items())
    print('CPU s0..4 match, both schedules exact stock, 16384 targets agree with other-nine scipy.')
    print('LR sums and squared sums')
    for s,seq in RATES.items():
        for t in (4096,8192,65536):
            if len(seq)>=t:
                x = seq[:t].astype(float)
                print(s,t,x.sum(),x@x,x[0],x[-1])
    print('source keys',SOURCES)
    print('arms', END, 'total steps per seed',2*BASE+sum(END.values()),'saved',len(KEYS))
    print('fork indices for weights, m, v, clock', {a:initial(a) for a in END})


def vector(ps):
    return th.cat([p.detach().flatten() for p in ps])


def put(ps,row):
    for p,x in zip(ps,row.split((16,256,160)),strict=True):
        p.detach().copy_(x.view_as(p))


def forward(net,x):
    return net[1](net[0](x[...,None])[1][0])


def states(opt):
    params = opt.param_groups[0]['params']
    return [[opt.state[p][name] for p in params] for name in ('step','exp_avg','exp_avg_sq')]


def install(opt,clock,m,v):
    t,first,second = states(opt)
    for x in t:
        x.fill_(clock)
    put(first,m)
    put(second,v)


def snapshot(opt,clock):
    t,first,second = states(opt)
    assert all(s.item()==clock for s in t)
    return vector(first),vector(second)

if __name__=='__main__' and sys.argv[1]=='check':
    check()
    sys.exit()


class Trainer:
    def __init__(self):
        self.net = initialize(PILOT).cuda()
        self.p = tuple(self.net.parameters())
        self.ghost = [th.nn.Parameter(th.zeros_like(p)) for p in self.p]
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        self.lr = th.zeros(1,device='cuda')
        self.rates = {k:th.tensor(x,device='cuda') for k,x in RATES.items()}
        self.seq = self.rates['E'].clone()
        self.length,self.raw,self.goal = th.zeros(3,BASE,device='cuda')
        self.zero = th.zeros(432,device='cuda')
        opt = dict(weight_decay=.001,fused=True,capturable=True)
        self.opt = th.optim.AdamW(self.p,lr=self.lr,**opt)
        self.gopt = th.optim.AdamW(self.ghost,lr=0.,**opt)
        self.graph,self.obs = {},{}
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        modes = ('N','T','G','L','S','K')
        with th.cuda.stream(stream):
            for mode in modes:
                self.step(mode)
        th.cuda.current_stream().wait_stream(stream)
        for mode in modes:
            g = th.cuda.CUDAGraph()
            with th.cuda.graph(g):
                self.step(mode)
            self.graph[mode] = g

    def step(self,mode):
        self.lr.copy_(self.seq.gather(0,self.t))
        self.opt.zero_grad(set_to_none=True)
        x = th.randn(1024,10,device='cuda')
        order = x.argsort(1)
        y = order[:,-2]
        if mode=='G':
            # Separate forward avoids sharing mutable cuDNN reserve space.
            g = th.autograd.grad(cross_entropy(forward(self.net,x),y),self.p)
            for p,d in zip(self.ghost,g,strict=True):
                p.grad = d
            self.gopt.step()
        if mode in 'TGK':
            y = projected(x,order)
        z = forward(self.net,x)
        cross_entropy(z,y).backward()
        self.obs[mode] = x,z.detach(),[p.grad for p in self.p]
        if mode in 'LSK':
            old = vector(self.p)
        self.opt.step()
        if mode in 'LSK':
            diff = vector(self.p)-old
            dist = diff.norm()[None]
            if mode=='S':
                self.raw.scatter_(0,self.t,dist)
                ratio = self.goal.gather(0,self.t)/dist.clamp_min(1e-20)
                put(self.p,old+diff*ratio)
                dist = (vector(self.p)-old).norm()[None]
            self.length.scatter_(0,self.t,dist)
        self.t.add_(1)

    def start(self,w,seed,s='E',clock=0,m=None,v=None):
        self.seq[:len(self.rates[s])].copy_(self.rates[s])
        self.t.zero_()
        put(self.p,w)
        install(self.opt,clock,self.zero if m is None else m,self.zero if v is None else v)
        th.cuda.manual_seed(seed)

    def advance(self,mode,steps):
        replay = self.graph[mode].replay
        for _ in range(steps):
            replay()

    def prefix(self,seed,base=BASE,window=SHADOW):
        init = th.from_numpy(flat(initialize(seed))).float().cuda()
        probes = []
        for mode in 'NT':
            self.start(init,seed+1000000)
            self.advance(mode,base-window)
            a = self.obs[mode][0][::511].clone()
            last = mode
            if mode=='T':
                install(self.gopt,base-window,*snapshot(self.opt,base-window))
                last = 'G'
            self.advance(last,window)
            b = self.obs[last][0][::511].clone()
            probes.append(th.stack((a,b)))
            assert self.t.item()==base and self.lr.item()==ARC[base-1]
            state = [vector(self.p),*snapshot(self.opt,base)]
            if mode=='N':
                normal = state
                rng = th.cuda.get_rng_state()
        assert th.equal(probes[0],probes[1]) and th.equal(rng,th.cuda.get_rng_state())
        src = th.stack([*state,*snapshot(self.gopt,base),*normal,init])
        assert len(src)==len(SOURCES)
        return src, probes[0]

    def branch(self,src,arm,seed):
        a,s = arm
        w,m,v,clock = initial(arm)
        extra = 3000000 if a=='U' else 2000000
        self.start(src[w],seed+extra,s,clock,None if m is None else src[m],None if v is None else src[v])
        return 'S' if a.islower() else 'K' if a=='K' else 'L'

    def run(self,seed,src,limit=BASE):
        weights,logs,refs,probes,rng,lastgrad = [],[],{},{},{},[]
        for arm,end in END.items():
            w,m,v,clock = initial(arm)
            mode = self.branch(src,arm,seed)
            if mode=='S':
                target = refs['FE' if arm=='iE' else 'A'+arm[1]]
                self.goal[:len(target)].copy_(target)
            prev = 0
            family = arm[0]=='U'
            for t in STEPS:
                if t>min(limit,end):
                    break
                self.advance(mode,t-prev)
                prev = t
                x,z,grads = self.obs[mode]
                current = vector(self.p)
                weights.append(current)
                probe = x[::511].clone()
                if (family,t) in probes:
                    assert th.equal(probe,probes[family,t])
                else:
                    probes[family,t] = probe
                if t==1:
                    if arm[1]=='E':
                        assert th.equal(current,src[w])
                    if arm in ('AC','FE','IE','NC','KC'):
                        lastgrad.append(vector(grads))
                    elif arm[0] not in 'UiI':
                        assert th.equal(vector(grads),lastgrad[0]),arm
                first,second = snapshot(self.opt,clock+t)
                length = self.length[:t].double()
                raw = self.raw[:t].double() if mode=='S' else length
                error = abs(length-self.goal[:t]) if mode=='S' else th.zeros_like(length)
                stats = [length.sum(),raw.sum(),length@length,length[-1],length.max(),error.max(),
                         (error/(length+1e-12)).max(),(current-src[w]).norm(),first.norm(),second.norm(),z.abs().max()]
                logs.append(th.stack(stats))
            assert self.t.item()==prev and self.lr.item()==RATES[arm[1]][prev-1]
            if arm in ('AC','AE','FE'):
                refs[arm] = self.length[:min(prev,SHORT)].clone()
            key = (family,prev)
            check_rng = th.cuda.get_rng_state()
            if key in rng:
                assert th.equal(check_rng,rng[key])
            rng[key] = check_rng
        out = {k:th.stack(v).cpu().numpy() for k,v in dict(w=weights,log=logs,
               g=lastgrad,x=[probes[k] for k in sorted(probes)]).items()}
        log = out['log']
        assert log.shape[1]==len(NORMS) and all(np.isfinite(x).all() for x in out.values())
        assert log[:,5].max()<1e-5, log[:,5:7].max(0)
        if limit==BASE:
            assert len(log)==len(KEYS)
            for arm in (a for a in END if a[0].islower()):
                ref = 'FE' if arm=='iE' else 'A'+arm[1]
                assert abs(log[INDEX[arm,SHORT],0]/log[INDEX[ref,SHORT],0]-1)<1e-5
        return out

    def train(self,seed):
        src,probe = self.prefix(seed)
        post = self.run(seed,src)
        return dict(src=src.cpu().numpy(),prex=probe.cpu().numpy(),**post)


def first_step_check(src,out,limit):
    """Independent double-precision AdamW from saved gradients, including aged zero resets."""
    src = np.asarray(src,dtype=float)
    grad = out['g'].astype(float)
    np.testing.assert_array_equal(grad[0],grad[1])
    pos = {k:i for i,k in enumerate(k for k in KEYS if k[1]<=limit)}
    worst = 0
    for a in END:
        if a[0]=='U':
            continue
        w,i,j,t = initial(a)
        m,v = (np.zeros(432) if k is None else src[k] for k in (i,j))
        g = grad[{'I':2,'i':2,'N':3,'K':4}.get(a[0],0)]
        mh = (.9*m+.1*g)/(1-.9**(t+1))
        vh = (.999*v+.001*g*g)/(1-.999**(t+1))
        d = -float(RATES[a[1]][0])*(.001*src[w]+mh/(np.sqrt(vh)+1e-8))
        if a[0].islower():
            goal = 'FE' if a=='iE' else 'A'+a[1]
            d *= out['log'][pos[goal,1],3]/max(np.linalg.norm(d),1e-20)
        diff = np.max(abs(out['w'][pos[a,1]] - (src[w]+d)))
        worst = max(worst,diff)
    assert worst < 1e-4, worst
    return worst


def pilot(tr):
    for mode in ('N','T'):
        seed = PILOT + (mode=='T')
        net = initialize(seed).cuda()
        opt = th.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001)
        sched = th.optim.lr_scheduler.LambdaLR(opt,lambda t:min(t/16384,1)*max(.01**(2*t/2**20),.01))
        th.cuda.manual_seed(seed+1000000)
        examples = []
        for t in range(32):
            x = th.randn(1024,10,device='cuda')
            y = x.argsort(1)[:,-2] if mode=='N' else th.tensor(reference(x.double().cpu().numpy()),device='cuda',dtype=th.float32)
            opt.zero_grad()
            cross_entropy(forward(net,x),y).backward()
            assert np.float32(opt.param_groups[0]['lr'])==ARC[t]
            opt.step()
            sched.step()
            examples.append((x,vector(net.parameters())))
        tr.start(th.from_numpy(flat(initialize(seed))).float().cuda(),seed+1000000)
        err = 0.
        for t,(x,w) in enumerate(examples):
            tr.advance(mode,1)
            assert tr.lr.item()==ARC[t] and th.equal(x,tr.obs[mode][0])
            err = max(err,(w-vector(tr.p)).abs().max().item())
        assert err<2e-5
        print('32 eager full batches and LR identical',mode,'max weight deviation',err)
    src,_ = tr.prefix(PILOT,1024,256)
    tr.start(src[-1],PILOT+1000000)
    tr.advance('T',768)
    m,v = [x.double() for x in snapshot(tr.opt,768)]
    net = initialize(PILOT).cuda()
    # Use a separate graph-free network to obtain the natural gradient before each T step.
    for _ in range(256):
        put(net.parameters(),vector(tr.p))
        tr.advance('T',1)
        x = tr.obs['T'][0]
        g = vector(th.autograd.grad(cross_entropy(forward(net,x),x.argsort(1)[:,-2]),tuple(net.parameters()))).double()
        m = .9*m+.1*g
        v = .999*v+.001*g*g
    th.testing.assert_close(th.stack((vector(tr.p),*snapshot(tr.opt,1024))),src[:3],atol=0,rtol=0)
    err = (th.stack((m,v))-src[3:5]).abs().amax(1)
    assert err.max().item()<1e-5
    print('T unchanged exactly by shadow over 256 steps; independent eager ghost m, v max errors',err.tolist())
    short = tr.run(PILOT,src,256)
    print('Short shared-data arms at synthetic clock 65536. Worst first weight error vs FP64',first_step_check(src.cpu().numpy(),short,256))
    print('Max absolute, relative equal-length discrepancy',short['log'][:,5:7].max(0))
    for mode in ('N','T','G','L','S'):
        tr.start(src[-1],PILOT+1000000)
        if mode=='G':
            install(tr.gopt,0,tr.zero,tr.zero)
        if mode=='S':
            tr.goal[:SHORT].copy_(tr.length[:SHORT])
        th.cuda.synchronize()
        start = time.monotonic()
        tr.advance(mode,SHORT)
        th.cuda.synchronize()
        print(mode,'us/step',1e6*(time.monotonic()-start)/SHORT)
        assert th.isfinite(vector(tr.p)).all().item()


def main():
    mode = sys.argv[1]
    assert mode in ('pilot','train','replay')
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.8,6*2**30/th.cuda.get_device_properties(0).total_memory))
    print(th.__version__,th.version.cuda,th.backends.cudnn.version(),th.cuda.get_device_name(),th.get_num_threads())
    tr = Trainer()
    if mode=='pilot':
        pilot(tr)
    else:
        first,count = map(int,sys.argv[2:4])
        assert FIRST<=first<first+count<=FIRST+64
        for seed in range(first,first+count):
            begin = time.monotonic()
            data = tr.train(seed)
            err = first_step_check(data['src'],data,BASE)
            path = CACHE/f'train{seed}.npz'
            if mode=='train':
                assert not path.exists()
                tmp = CACHE/f'tmp{seed}.npz'
                np.savez(tmp,**data)
                tmp.rename(path)
            else:
                with np.load(path) as f:
                    for k,v in data.items():
                        np.testing.assert_array_equal(v,f[k])
                print('Bitwise replay all starts, gradients, checkpoints, norms, batch probes and moments')
            print(seed,digest(data.values()),'first-step max error',f'{err:.4g}','wall',round(time.monotonic()-begin,3))
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mem = th.cuda.max_memory_reserved()/2**20
    print('peak RSS MiB',rss,'CUDA reserved MiB',mem)
    assert rss<3400 and mem<8192


if __name__=='__main__':
    main()
