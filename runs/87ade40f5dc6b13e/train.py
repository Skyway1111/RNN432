"""Stock ARC prefixes. GPU graph and exact optimizer/RNG forks adapted from 6b57daa."""
import os
import sys
import time
import resource
start = time.monotonic()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch as th
from torch.nn.functional import cross_entropy

from az.zoo import checkpoint, initialize, flat
from spec import A, CACHE, FIRST, FORK, PILOT, RATES, SCALE, STOP, TIMES, dates, digest

CUSTOM = 'ABCDQ'


def gradient(z, y, arm):
    one = th.zeros_like(z).scatter_(1, y[:,None], 1)
    if arm == 'Q':
        return (z-z.mean(1, keepdim=True))*.1 - A*(one-.1)
    p = z.softmax(1)
    l = A*(p-one)
    k = p-.1 - A*(one-.1)
    if arm in 'AB':
        proj = ((1-A)/.9)*(p.gather(1, y[:,None])-.1)*(one-.1)
        return l+proj if arm == 'A' else k-proj
    d, r = (k,l) if arm == 'C' else (l,k)
    return d*(r.norm(dim=1, keepdim=True)/d.norm(dim=1, keepdim=True).clamp_min(1e-12))


def backward(z, y, arm):
    if arm in CUSTOM:
        z.backward(gradient(z.detach(), y, arm)/len(y))
    elif arm == 'T':
        (A**2*cross_entropy(z/A, y)).backward()
    else:
        loss = cross_entropy(z,y,label_smoothing=1-SCALE.get(arm, 1))
        (loss*A if arm == 'L' else loss).backward()


def reference(z, y, arm):
    """Direct probabilities and orthogonal projection independent of the training implementation."""
    one = th.nn.functional.one_hot(y,10).to(z)
    if arm == 'T':
        return A*(th.softmax(z/A,1)-one)
    if arm == 'Q':
        return (z@ (th.eye(10,device=z.device,dtype=z.dtype)-.1))/10 - A*(one-.1)
    p = z.softmax(1)
    k = p-((1-A)*.1 + A*one)
    l = A*(p-one)
    if arm in 'AB':
        projection = (((k-l)*(one-.1)).sum(1,True)/((one-.1)**2).sum(1,True))*(one-.1)
        return l+projection if arm == 'A' else k-projection
    if arm in 'CD':
        d,r = (k,l) if arm == 'C' else (l,k)
        return th.nn.functional.normalize(d)*r.norm(dim=1,keepdim=True)
    a = SCALE.get(arm,1)
    return l if arm=='L' else p-(a*one+(1-a)/10)


def check():
    for s in range(5):
        np.testing.assert_array_equal(flat(initialize(s)),np.concatenate([v.ravel() for v in checkpoint(s,0)]))
    for warmup,r in zip([16384,4096], RATES):
        native = [.01*(min(i/warmup,1)*max(.01**(2*i/2**20),.01)) for i in range(len(r))]
        np.testing.assert_array_equal(r.astype('f'), np.array(native, 'f'))
    rng = th.Generator().manual_seed(PILOT)
    z = th.randn((8192,10), generator=rng, dtype=th.float64).requires_grad_()
    y = th.randint(10,(len(z),), generator=rng)
    for a in 'NKTLsb'+CUSTOM:
        z.grad = None
        backward(z,y,a)
        err = (z.grad*len(z)-reference(z.detach(),y,a)).abs().max().item()
        assert err < 1e-12, (a,err)
    v = {a:reference(z.detach(), y, a) for a in 'NKLABCD'}
    np.testing.assert_allclose(v['A']+v['B'], v['K']+v['L'],atol=1e-14)
    assert ((v['A']-v['L'])*(v['B']-v['L'])).sum(1).abs().max()<1e-14
    for left,right in ('CL','DK'):
        th.testing.assert_close(v[left].norm(dim=1),v[right].norm(dim=1))
    for h in (1e-3,1e-4):
        err = abs(reference(h*z.detach(),y,'T')-reference(h*z.detach(),y,'K')).max()
        print('T-K max gradient difference at scale',h,float(err))
    print('s0..4 exact, both LR sequences exact FP32, logit VJPs and decomposition pass 8192 random rows')
    print('Plan arms', STOP,'updates per seed',sum(STOP.values())-sum(x[1] for x in FORK.values()))


def vector(net):
    return th.cat([p.detach().flatten() for p in net.parameters()])


class Trainer:
    def __init__(self):
        self.net = initialize(PILOT).cuda()
        self.t = th.zeros(1, dtype=th.long, device='cuda')
        self.lr = th.zeros(1,device='cuda')
        self.rates = th.tensor(RATES, dtype=th.float32,device='cuda')
        self.opt = th.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=.001,
                                  fused=True, capturable=True)
        self.distance = th.zeros((3,8192),device='cuda')
        self.graph, self.x, self.z = {}, {}, {}
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for mode in ['N','K','T','J','M',*CUSTOM,'L','b','s']:
                self.step(mode)
        th.cuda.current_stream().wait_stream(stream)
        for mode in 'NKJMTFLWsb'+CUSTOM:
            g = th.cuda.CUDAGraph()
            with th.cuda.graph(g):
                self.step(mode)
            self.graph[mode] = g

    def step(self, mode):
        self.lr.copy_(self.rates[int(mode in 'FW')].gather(0,self.t))
        self.opt.zero_grad(set_to_none=True)
        x = th.randn(1024,10, device='cuda')
        y = x.argsort(-1)[:, -2]
        h = self.net[0](x[...,None])[1]
        z = self.net[1](h[0])
        arm = {'J':'K', 'M':'N', 'F':'N', 'W':'K'}.get(mode,mode)
        backward(z,y,arm)
        if mode in 'JM':
            old = vector(self.net)
        self.opt.step()
        if mode in 'JM':
            diff = vector(self.net)-old
            dist = diff.norm()[None]
            if mode == 'J':
                self.distance[0].scatter_(0,self.t,dist)
            else:
                self.distance[2].scatter_(0,self.t,dist)
                ratio = self.distance[0].gather(0,self.t)/dist.clamp_min(1e-20)
                new = old + ratio*diff
                for p,row in zip(self.net.parameters(),new.split([16,256,160]),strict=True):
                    p.detach().copy_(row.view_as(p))
                self.distance[1].scatter_(0,self.t,(vector(self.net)-old).norm()[None])
        self.t.add_(1)
        self.x[mode], self.z[mode] = x,z.detach()

    def reset(self,seed):
        self.net.load_state_dict(initialize(seed).state_dict())
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()
        self.t.zero_()
        th.cuda.manual_seed(seed+1000000)

    def state(self):
        return [self.t, self.lr, *(p.detach() for p in self.net.parameters()),
                *(v for s in self.opt.state.values() for v in s.values())]

    def snapshot(self):
        return [p.clone() for p in self.state()],th.cuda.get_rng_state()

    def restore(self, fork):
        values, rng = fork
        for p,s in zip(self.state(),values,strict=True):
            p.copy_(s)
        th.cuda.set_rng_state(rng)

    def path(self,arm,grid,forks,track=True):
        rows, probes, maximum = [vector(self.net)], [], []
        for t,u in zip(grid,grid[1:]):
            mode = 'J' if track and arm=='K' and u<=8192 else arm
            replay = self.graph[mode].replay
            for _ in range(u-t):
                replay()
            rows.append(vector(self.net))
            probes.append(self.x[mode][::511].clone())
            maximum.append(self.z[mode].abs().max())
            if (arm,u) in forks:
                forks[arm,u] = self.snapshot()
        assert self.t.item()==grid[-1] and self.lr.item()==np.float32(RATES[int(arm in 'FW'),grid[-1]-1])
        assert all(v['step'].item()==grid[-1] for v in self.opt.state.values())
        return [th.stack(a).cpu().numpy() for a in (rows,probes,maximum)]

    def train(self,seed):
        data = {}
        forks = {(a,t):None for a,t,_ in FORK.values()}
        peak = {}
        for arm in STOP:
            if arm in FORK:
                parent, start_step, mode = FORK[arm]
                self.restore(forks[parent,start_step])
            else:
                self.reset(seed)
                start_step, mode = 0,arm
            grid = dates(arm)
            i = grid.searchsorted(start_step)
            rows,x,z = self.path(mode,grid[i:],forks if not i else {},track=arm=="K")
            if arm=='K':
                target_distance = self.distance[0].clone()
            if arm=='N':
                common = x
            np.testing.assert_array_equal(common[i:i+len(x)],x)
            if i:
                np.testing.assert_array_equal(data[parent][i],rows[0])
                rows = np.concatenate([data[parent][:i],rows])
                z = np.concatenate([peak[parent][:i],z])
            if not (np.isfinite(rows).all() and np.isfinite(z).all()):
                print('NONFINITE',seed,arm,grid[1:][~np.isfinite(z)],flush=True)
            data[arm], peak[arm] = rows,z
            np.testing.assert_array_equal(data['N'][0],rows[0])
        assert th.equal(target_distance,self.distance[0])
        data['peak'] = np.concatenate(list(peak.values()))
        data['distance'] = self.distance.cpu().numpy().copy()
        data['probes'] = common
        d, m, _ = data['distance'].astype(float)
        assert d[0]==m[0]==0 and (d[1:]>0).all() and (m[1:]>0).all()
        assert abs(d-m).max() < 1e-6 and abs(d.sum()-m.sum()) < 1e-4
        return data


def pilot(tr):
    for arm in 'NKTLsbFW'+CUSTOM:
        seed = PILOT + (arm=='T')
        net = initialize(seed).cuda()
        opt = th.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001)
        warmup = 4096 if arm in 'FW' else 16384
        schedule = th.optim.lr_scheduler.LambdaLR(
            opt,lambda t: min(t/warmup,1)*max(.01**(2*t/2**20),.01))
        th.cuda.manual_seed(seed+1000000)
        xs, ref = [], []
        for j in range(32):
            x = th.randn(1024,10,device='cuda')
            y = x.argsort(-1)[:, -2]
            z = net[1](net[0](x[...,None])[1][0])
            opt.zero_grad()
            a = {'F':'N','W':'K'}.get(arm,arm)
            if a in CUSTOM:
                z.backward(reference(z.detach().double(),y,a).float()/len(y))
            elif a in SCALE:
                label = SCALE[a]*th.nn.functional.one_hot(y,10)+(1-SCALE[a])/10
                cross_entropy(z,label).backward()
            elif a == 'T':
                (A**2*cross_entropy(z/A,y)).backward()
            else:
                (cross_entropy(z,y)*(A if a=='L' else 1)).backward()
            opt.step()
            schedule.step()
            xs.append(x)
            ref.append(vector(net))
        tr.reset(seed)
        err = 0
        for j in range(32):
            tr.graph[arm].replay()
            assert tr.lr.item()==np.float32(RATES[int(arm in 'FW'),j])
            assert th.equal(xs[j],tr.x[arm])
            err = max(err,(ref[j]-vector(tr.net)).abs().max().item())
        print(f'pilot {arm} stock 32 steps, batches/rates exact, max weight diff {err:.4g}')
        assert err < 2e-5
    grid = TIMES[TIMES<=8192]
    for arm in 'NKTMLABCDQ':
        tr.reset(PILOT)
        now = time.monotonic()
        w,x,z = tr.path(arm,grid,{})
        assert np.isfinite(w).all() and np.isfinite(z).all()
        if arm=='N':
            ref = x
        if arm=='K':
            k = w
        np.testing.assert_array_equal(ref,x)
        print(f'pilot {arm} 8192 steps {(time.monotonic()-now)/8192*1e6:.3f} us/update peak {z.max():.3g}')
    a,b,c = tr.distance.cpu().numpy()
    print('pilot M max norm error, total path K/M/unscaled M',abs(a-b).max(),a.sum(),b.sum(),c.sum())
    assert abs(a-b).max()<1e-6
    tr.reset(PILOT)
    fork = {('K',4096):None}
    path = tr.path('K',grid,fork,False)[0]
    np.testing.assert_array_equal(k,path)
    tr.restore(fork['K',4096])
    np.testing.assert_array_equal(k[grid>=4096],tr.path('K',grid[grid>=4096],{},False)[0])
    guard = tr.distance[0].clone()
    tr.restore(fork['K',4096])
    tr.path('K',np.array([4096,4352]),{},False)
    assert th.equal(guard,tr.distance[0])
    print('Untracked K, tracked and forked continuation bit-identical at all pilot checkpoints; distance log preserved')


def main():
    op = sys.argv[1]
    if op=='check':
        check()
        return
    assert op in ('pilot','train','replay')
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.8,6*2**30/th.cuda.get_device_properties(0).total_memory))
    print('torch',th.__version__,th.version.cuda,th.backends.cudnn.version(),
          th.cuda.get_device_name(),'threads',th.get_num_threads())
    tr = Trainer()
    if op == 'pilot':
        pilot(tr)
    else:
        first,count = map(int,sys.argv[2:4])
        for seed in range(first,first+count):
            begin = time.monotonic()
            data = tr.train(seed)
            path = CACHE/f'train{seed}.npz'
            if op=='train':
                np.savez(path,**data)
            else:
                old = np.load(path)
                for a in data:
                    np.testing.assert_array_equal(data[a],old[a])
                print('Exact replay all arms, all weights, pairing probes, logit checks and step norms')
            print(f'seed={seed} hash={digest(data.values())} paired=all wall={time.monotonic()-begin:.3f}s')
    th.cuda.synchronize()
    mem = th.cuda.max_memory_reserved()/2**20
    print(f'cuda peak {mem:.1f} MiB')
    assert mem < 8192


if __name__=='__main__':
    main()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(f'wall={time.monotonic()-start:.3f}s CPU={time.process_time():.3f}s RSS={rss:.1f}MiB')
    assert rss < 4096
