"""CUDA hard-label CE followed by an optional physical projection on the readout."""
from functools import cache
import sys
import resource
from time import monotonic
import torch as th
from az import zoo
from spec import *

th.set_num_threads(1)
th.set_num_interop_threads(1)

def init(first,n):
    w = np.stack([zoo.flat(zoo.initialize(first+i)) for i in range(n)]).astype('f')
    return np.stack((w,w*0,w*0),1)

@cache
def kernel():
    assert th.cuda.is_available()
    props = th.cuda.get_device_properties(0)
    th.cuda.set_per_process_memory_fraction(min(.6,5*2**30/props.total_memory))
    th.cuda.manual_seed(DEV+999)
    print('torch',th.__version__,th.version.cuda,props.name,th.get_num_threads())
    return th.cuda._compile_kernel((HERE/'grad.cu').read_text(),'backward')

def gradient(op,x,w,mode=None):
    n,a,d = w.shape
    assert x.shape==(n,1024,10) and d==432
    assert all(t.is_cuda and t.dtype==th.float and t.is_contiguous() for t in (x,w))
    tmp = th.empty(n,a,64,27,16,device='cuda')
    args = [x,w,tmp,a] if mode is None else [x,w,tmp,a,mode]
    op(grid=(64,n*a,1),block=(256,1,1),args=args)
    g = tmp.sum(2)
    return th.cat((g[:,:,0],g[:,:,1:17].mT.flatten(2),g[:,:,17:].flatten(2)),2)

def schedule():
    t = np.arange(2**17,dtype=float)
    lr = .01*np.minimum(1,t/16384)*np.maximum(.01,.01**(2*t/2**20))
    return np.stack((1-lr*.001,lr/(1-.9**(t+1)),1/np.sqrt(1-.999**(t+1))),1).astype('f')

def cuda(arr):
    return th.as_tensor(arr,device='cuda',dtype=th.float32)

class Chain:
    def setup(self):
        return kernel()

    def gradients(self,x):
        return gradient(self.op,x,self.w)

    def __init__(self,n,a=1):
        self.n,self.a = n,a
        self.op = self.setup()
        self.w,self.m,self.v = th.zeros(3,n,a,432,device='cuda').unbind()
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        self.coefficients = cuda(schedule())
        self.p,self.q = th.zeros(2,n,a,2,160,device='cuda').unbind()
        self.target = th.zeros(n,a,2,device='cuda')
        self.work = th.zeros(n,a,3,device='cuda',dtype=th.double)
        # Both graphs draw exactly one fresh batch per start per step.
        self.graph = {}
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        for constrain in ([False,True] if a>1 else [False]):
            with th.cuda.stream(stream):
                for _ in range(3):
                    self.step(constrain)
            th.cuda.current_stream().wait_stream(stream)
            graph = th.cuda.CUDAGraph()
            with th.cuda.graph(graph,stream=stream):
                x = self.step(constrain)
            self.graph[constrain] = graph,x
        self.event = th.cuda.Event(blocking=True)

    def project(self):
        o = self.w[:,:,272:]
        def offset():
            return ((o-o[:,:1]).unsqueeze(-2)*self.p).sum(-1)
        edit = (self.q*(self.target-offset()).unsqueeze(-1)).sum(-2)
        old = o.clone()
        o.add_(edit)
        work = (o-old).norm(dim=-1)
        self.work[:,:,0].add_(work)
        self.work[:,:,1].add_(work.square())
        err = (self.target-offset()).abs().amax(-1)
        self.work[:,:,2].copy_(th.maximum(err,self.work[:,:,2]))

    def step(self,constrain):
        x = th.randn(self.n,1024,10,device='cuda')
        g = self.gradients(x)
        decay,alpha,inv = self.coefficients.index_select(0,self.t)[0].unbind()
        self.m.lerp_(g,.1)
        self.v.mul_(.999).addcmul_(g,g,value=.001)
        self.w.mul_(decay).sub_((alpha*self.m)/(self.v.sqrt()*inv+1e-8))
        if constrain:
            self.project()
        self.t.add_(1)
        return x

    def reset(self,state,age,key,design=None):
        s = cuda(state)
        assert s.shape==(self.n,3,432)
        for block,src in zip((self.w,self.m,self.v),s.unbind(1)):
            block.copy_(src[:,None])
        self.work.zero_()
        if design is not None:
            delta,p,q = [cuda(design[k]) for k in ('delta','p','q')]
            self.w[:,:,272:].add_(delta)
            self.p.copy_(p)
            self.q.copy_(q)
            self.target.copy_((p*delta.unsqueeze(-2)).sum(-1))
        self.t.fill_(age)
        th.cuda.manual_seed(key)

    def advance(self,steps,constrain=False):
        graph,self.x = self.graph[constrain]
        for t in range(0,steps,128):
            for _ in range(min(steps-t,128)):
                graph.replay()
            self.event.record()
            self.event.synchronize()

    def state(self):
        return th.stack((self.w,self.m,self.v),2).cpu().numpy()

    def probes(self):
        return self.x[:,[0,511,1023]].cpu().numpy()

    def path(self,state,age,key,design,grid=GRID):
        self.reset(state,age,key,design)
        rows,xs,work = [],[],[]
        last = 0
        for k in grid:
            if k>last:
                assert not last<512<k
                self.advance(k-last,k<=512)
                xs.append(self.probes())
            assert self.t.item()==age+k
            rows.append(self.w.cpu().numpy())
            work.append(self.work.cpu().numpy())
            last = k
        return dict(w=np.stack(rows,1),x=np.stack(xs,1),work=np.stack(work,1),
                    moments=self.state()[:,:,1:])

def resources():
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mem = th.cuda.max_memory_reserved()/2**20
    print('peak RSS and CUDA reserved MiB',rss,mem)
    assert rss<2950 and mem<5120

def pilot():
    n = 3
    trainer = Chain(n)
    s = init(DEV,n)
    trainer.reset(s,0,DEV+20)
    trainer.advance(128)
    prev = trainer.state()[:,0]
    trainer.advance(1)
    x = trainer.x.cpu()
    g = gradient(trainer.op,trainer.x,cuda(prev[:,None,0])).cpu().numpy()
    for i in range(n):
        net = zoo.initialize(DEV+i)
        th.nn.utils.vector_to_parameters(th.tensor(prev[i,0]),net.parameters())
        _,h = net[0](x[i,:,:,None])
        y = x[i].sort(dim=1,stable=True).indices[:,-2]
        th.nn.functional.cross_entropy(net[1](h[0]),y).backward()
        ref = th.cat([p.grad.flatten() for p in net.parameters()]).numpy()
        print('CE gradient discrepancy',float(abs(ref-g[i,0]).max()))
        np.testing.assert_allclose(g[i,0],ref,rtol=1e-4,atol=3e-6)
    chain = Chain(n,3)
    chain.reset(s,0,DEV+20)
    chain.advance(128,True)
    chain.advance(1)
    np.testing.assert_array_equal(chain.state(),np.repeat(trainer.state(),3,1))
    np.testing.assert_array_equal(chain.probes(),trainer.probes())
    print('pilot graph equality and arms OK')

def prefix(groups):
    c = Chain(GROUP)
    for j in groups:
        tic = monotonic()
        c.reset(init(START+j*GROUP,GROUP),0,START+1000+j)
        last = 0
        for age in AGES:
            c.advance(age-last)
            assert c.t.item()==age
            store(file('prefix',j,age),s=c.state()[:,0],x=c.probes())
            last = age
        print('prefix group',j,'elapsed',monotonic()-tic)

def live(age,rep,groups):
    c = Chain(GROUP,len(ARMS))
    for j in groups:
        tic = monotonic()
        s = read(file('prefix',j,age))['s']
        dirs = read(file('design',j,age))
        key = START+1000+100*(1+AGES.index(age)+3*rep)+j
        obs = c.path(s,age,key,dirs)
        store(file('live',j,age,rep),**obs)
        print('live',age,rep,j,monotonic()-tic)

if __name__=='__main__':
    mode,*args = sys.argv[1:]
    if mode=='pilot':
        pilot()
    elif mode=='prefix':
        prefix(list(map(int,args)) or range(COUNT//GROUP))
    elif mode=='live':
        live(int(args[0]),int(args[1]),list(map(int,args[2:])) or range(COUNT//GROUP))
    else:
        raise ValueError(mode)
    resources()
