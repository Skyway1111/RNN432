"""Common FP32 training graph. First & second moments stay live on each fork."""
import os
import resource
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch as th

from az.zoo import initialize, flat
from spec import ARMS, CACHE, CUT, DEV, HERE, LR, SPEC, digest, np


def setup():
    assert th.cuda.is_available() and th.get_num_threads()<=2
    th.cuda.manual_seed(DEV+90)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.7,6*2**30/th.cuda.get_device_properties(0).total_memory))
    print('torch CUDA GPU threads',th.__version__,th.version.cuda,th.cuda.get_device_name(),th.get_num_threads())
    return th.cuda._compile_kernel((HERE/'grad.cu').read_text(),'gradient')


def resources():
    th.cuda.synchronize()
    ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    vram = th.cuda.max_memory_reserved()/2**20
    print('peak RSS and CUDA reserved MiB',ram,vram)
    assert ram<3750 and vram<7168


def initial(first,n):
    w = np.stack([flat(initialize(i)) for i in range(first,first+n)]).astype('f')
    return np.stack((w,np.zeros_like(w),np.zeros_like(w)),1)


def gradient(kernel,x,w,ids,k):
    n = len(w)
    assert x.shape==(n//k,1024,10) and w.shape==(n,432) and ids.shape==(n,4)
    assert w.dtype==x.dtype==th.float32 and ids.dtype==th.int32
    assert n%k==0 and all(v.is_cuda and v.is_contiguous() for v in (x,w,ids))
    tmp = th.empty(n,64,32,16,device='cuda')
    kernel(grid=(64,n,1),block=(256,1,1),args=[x,w,ids,tmp,k])
    p = tmp.sum(1)
    g = th.cat((p[:,0],p[:,1:17].transpose(1,2).flatten(1),p[:,17:27].flatten(1)),1)
    return g,p[:,27:]


def layout(arms,sites):
    n,k = len(sites),len(arms)
    ids = np.empty((n,k,4),'i')
    ids[:,:,0] = sites[:,0:1]
    ids[:,:,1:] = np.array([SPEC[name] for name in arms])-[1,0,0]
    site = np.where([name in ('other','CEother') for name in arms],sites[:,1:2],sites[:,0:1])
    assert np.all((site>=0)&(site<16))
    return ids.reshape(-1,4), (16+17*site).reshape(-1,1)


class Trainer:
    def __init__(self,kernel,n,arms=('N',)):
        self.kernel,self.n,self.arms = kernel,n,arms
        b = self.b = len(arms)*n
        self.active = 'U' in arms
        self.w = th.nn.Parameter(th.zeros(b,432,device='cuda'))
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        self.lr = th.zeros(1,device='cuda')
        self.rates = th.tensor(LR,device='cuda')
        self.opt = th.optim.AdamW([self.w],lr=self.lr,fused=True,capturable=True,weight_decay=.001)
        self.ids = th.zeros(b,4,dtype=th.int32,device='cuda')
        self.sites = th.zeros(b,1,dtype=th.long,device='cuda')
        self.log = th.zeros(b,15,dtype=th.float64,device='cuda')
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(3):
                self.step()
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph,stream=stream):
            self.step()

    def step(self):
        self.lr.copy_(self.rates.gather(0,self.t))
        x = self.x = th.randn(self.n,1024,10,device='cuda')
        # Random signs drawn on every path so the data stream is identical in a one-arm replay.
        self.coins = (th.rand(self.n,2,device='cuda')>=.5).float()*2-1
        w = self.w.detach()
        g,aux = gradient(self.kernel,x,w,self.ids,len(self.arms))
        if self.active:
            old = w.clone()
            by_site = self.terms = aux.gather(2,self.ids[:,0,None,None].long().expand(-1,5,1)).squeeze(2)
            delta = by_site[:,0]*self.ids[:,3].sign()
            d = delta.view(self.n,-1)
            for i,(arm,sign,other) in enumerate([('U','sign','other'),('CEh','CEsign','CEother')]):
                if sign in self.arms:
                    d[:,self.arms.index(sign)].copy_(d[:,self.arms.index(arm)]*self.coins[:,i])
                if other in self.arms:
                    d[:,self.arms.index(other)].copy_(d[:,self.arms.index(arm)])
            delta = self.delta = delta[:,None]
            original = g.gather(1,self.sites)
            g.scatter_(1,self.sites,original-delta)
        self.w.grad = g
        self.opt.step()
        if self.active:
            v = self.opt.state[self.w]['exp_avg_sq'].gather(1,self.sites)
            diff = w-old
            stats = th.cat((by_site[:,1:],delta,delta.abs(),delta.square(),original,original.square(),
                            g.gather(1,self.sites).square(),diff.norm(dim=1,keepdim=True),
                            diff.gather(1,self.sites).abs(),g.norm(dim=1,keepdim=True),
                            delta.abs()/(v.sqrt()+1e-8), (original*(original-delta)<0).float()),1)
            self.log.add_(stats)
        self.t.add_(1)

    def start(self,state,t,seed,sites=None):
        n,k = self.n,len(self.arms)
        if sites is None:
            assert not self.active
            sites = np.zeros((n,2),int)
        for buf,src in zip((self.ids,self.sites),layout(self.arms,sites)):
            buf.copy_(th.as_tensor(src,device='cuda'))
        data = th.as_tensor(state,device='cuda')
        if data.ndim==3:
            data = data[:,None].expand(-1,k,-1,-1)
        assert data.shape==(n,k,3,432) and data.dtype==th.float32
        st = self.opt.state[self.w]
        for buf,src in zip((self.w.detach(),st['exp_avg'],st['exp_avg_sq']),data.reshape(self.b,3,432).unbind(1)):
            buf.copy_(src)
        self.log.zero_()
        self.t.fill_(t)
        st['step'].fill_(t)
        th.cuda.manual_seed(seed)

    def state(self):
        st = self.opt.state[self.w]
        t = self.t.item()
        assert st['step'].item()==t and (not t or self.lr.item()==LR[t-1])
        p = th.stack((self.w.detach(),st['exp_avg'],st['exp_avg_sq']),1)
        return p.view(self.n,len(self.arms),3,432).cpu().numpy()

    def advance(self,num):
        replay = self.graph.replay
        for _ in range(num):
            replay()

    def run(self,grid):
        w,x,logs = [],[],[]
        t = self.t.item()
        for end in grid:
            assert end>t
            self.advance(end-t)
            w.append(self.w.detach().clone())
            x.append(self.x[:,[0,511,1023]].clone())
            logs.append(self.log.clone())
            t = end
        def merge(items):
            return th.stack(items,1).view(self.n,len(self.arms),len(grid),-1).cpu().numpy()
        out = dict(w=merge(w),x=th.stack(x,1).cpu().numpy(),state=self.state())
        assert self.t.item()==t
        if self.active:
            log = out['log'] = merge(logs)
            for arm,sign,other in [('U','sign','other'),('CEh','CEsign','CEother')]:
                for name in (sign,other):
                    if name in self.arms:
                        np.testing.assert_array_equal(log[:,self.arms.index(arm),:,5:7],
                                                      log[:,self.arms.index(name),:,5:7])
        for key,val in out.items():
            assert np.isfinite(val).all(),key
        return out
