"""Grouped FP32 BPTT and paired AdamW forks. Derived from clock-persistence 7e2caa3."""
import os
import resource
from functools import cache
from time import monotonic
from spec import *
import torch as th
from az.zoo import initialize, flat

th.set_num_threads(1)
th.set_num_interop_threads(1)
TEACH = dict(adj=89,far=49,pair=78)


def init(first,n):
    w = np.stack([flat(initialize(int(i))) for i in range(first,first+n)]).astype('f')
    return np.stack((w,w*0,w*0),1)


@cache
def compile_grad():
    assert th.cuda.is_available()
    th.cuda.set_per_process_memory_fraction(min(.6,5*2**30/th.cuda.get_device_properties(0).total_memory))
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True
    th.cuda.manual_seed(DEV+999)
    print('PyTorch CUDA GPU threads',th.__version__,th.version.cuda,th.cuda.get_device_name(),th.get_num_threads())
    return th.cuda._compile_kernel((HERE/'grad.cu').read_text(),'backward')


def grad(kernel,x,w,label):
    n,b = len(x),len(w)
    assert b%n==0 and x.shape==(n,1024,10) and label.shape==(b,) and w.shape==(b,432)
    assert x.dtype==w.dtype==th.float32 and label.dtype==th.int32
    assert all(z.is_cuda and z.is_contiguous() for z in (x,w,label))
    tmp = th.empty((b,64,27,16),device='cuda')
    kernel(grid=(64,b,1),block=(256,1,1),args=[x,w,label,tmp,b//n])
    p = tmp.sum(1)
    return th.cat((p[:,0],p[:,1:17].transpose(1,2).flatten(1),p[:,17:].flatten(1)),1)


def positions(ids):
    c,j,k,r = ids.T
    return np.stack([16+16*t+s for t,s in [(c,j),(c,k),(c,c),(r,j),(r,k),(r,r)]],1)


class Chain:
    def __init__(self,n,arms=('N',),active=False):
        a = self.a = len(arms)
        self.n,self.active = n,active
        self.kernel = compile_grad()
        self.w = th.nn.Parameter(th.zeros(n*a,432,device='cuda'))
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        self.lr = th.zeros(1,device='cuda')
        self.rates = th.tensor(LR,device='cuda')
        labels = [TEACH.get(arm,-1) if active else -1 for arm in arms]
        self.label = th.tensor(labels*n,device='cuda',dtype=th.int32)
        if active:
            assert arms==ARMS
            self.pos = th.zeros(n,6,dtype=th.long,device='cuda')
            # Primary, sign sham, offsite, double freeze and half dose.
            self.order = th.tensor([1,2,3,4,5,6,7,8,9,13,13,14,15],device='cuda')
            self.edges = th.tensor([0,1,2,0,1,2,3,4,5,0,1,0,1],device='cuda')
            self.row = th.arange(n,device='cuda')[:,None]*a+self.order[None]
            self.stat = th.zeros(n,13,4,dtype=th.float64,device='cuda')
        self.opt = th.optim.AdamW([self.w],lr=self.lr,weight_decay=.001,fused=True,capturable=True)
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(3):
                self.step()
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph,stream=stream):
            self.step()
        self.done = th.cuda.Event(blocking=True)

    def step(self):
        self.lr.copy_(self.rates.gather(0,self.t))
        self.x = th.randn(self.n,1024,10,device='cuda')
        # Same RNG calls for native, paired branch and replays.
        self.coin = (th.rand(self.n,3,device='cuda') >= .5).float()*2-1
        w = self.w.detach()
        self.w.grad = grad(self.kernel,self.x,w,self.label)
        if self.active:
            loc = self.row,self.pos[:,self.edges]
            decay = w[loc]*(1-.001*self.lr)
        self.opt.step()
        if self.active:
            now = w[loc]
            raw = decay-now
            d = raw[:,:3]
            diff = th.cat((d,d*self.coin,raw[:,6:11],raw[:,11:]*.5),1)
            after = now+diff
            after[:,:3].copy_(decay[:,:3])
            after[:,6:11].copy_(decay[:,6:11])
            w[loc] = after
            self.stat.add_(th.stack((diff,diff.abs(),diff.square(),(after-now-diff).abs()),2))
        self.t.add_(1)

    def start(self,state,t,seed,ids=None):
        src = th.as_tensor(state,device='cuda')
        if src.ndim==3:
            src = src[:,None].expand(-1,self.a,-1,-1)
        assert src.shape==(self.n,self.a,3,432) and src.dtype==th.float32
        self.t.fill_(t)
        st = self.opt.state[self.w]
        st['step'].fill_(t)
        for z,q in zip((self.w.detach(),st['exp_avg'],st['exp_avg_sq']),src.reshape(-1,3,432).unbind(1)):
            z.copy_(q)
        if self.active:
            assert ids.shape==(self.n,4) and all(len(np.unique(p))==4 for p in ids)
            self.pos.copy_(th.as_tensor(positions(ids),device='cuda'))
            self.stat.zero_()
        th.cuda.manual_seed(seed)

    def advance(self,count):
        replay = self.graph.replay
        for k in range(0,count,128):
            for _ in range(min(count-k,128)):
                replay()
            self.done.record()
            self.done.synchronize()

    def state(self):
        st = self.opt.state[self.w]
        t = self.t.item()
        assert st['step'].item()==t and (not t or self.lr.item()==LR[t-1])
        s = th.stack((self.w.detach(),st['exp_avg'],st['exp_avg_sq']),1)
        return s.reshape(self.n,self.a,3,432).cpu().numpy()

    def frames(self,grid):
        out,inputs,logs = [],[],[]
        t = self.t.item()
        for age in grid:
            assert age>t
            self.advance(age-t)
            out.append(self.w.detach().reshape(self.n,self.a,432).clone())
            inputs.append(self.x[:,[0,511,1023]].clone())
            if self.active:
                logs.append(self.stat.clone())
            t = age
        w = th.stack(out,2).cpu().numpy()
        x = th.stack(inputs,1).cpu().numpy()
        assert self.t.item()==grid[-1]
        result = dict(w=w,x=x,state=self.state())
        if self.active:
            result['log'] = th.stack(logs,1).cpu().numpy()
            for i in [3]:
                np.testing.assert_array_equal(result['log'][:,:,i:i+3,1:3],result['log'][:,:,:3,1:3])
        for k,val in result.items():
            if not np.isfinite(val).all():
                print('ALERT nonfinite',k,np.where(~np.isfinite(val).reshape(len(val),-1).all(1))[0])
        return result


def resources():
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mb = th.cuda.max_memory_reserved()/2**20
    print('peak RSS and CUDA reserved MiB',rss,mb)
    assert rss<3500 and mb<6144
