"""Paired hard-label GPU training. BPTT and graph based on threshold-origin 2f3cbf16."""
from functools import cache
import resource
import sys
from time import monotonic
import torch as th
from az import zoo
from spec import *

th.set_num_threads(1)
th.set_num_interop_threads(1)

def initial(key,n):
    w = np.stack([zoo.flat(zoo.initialize(key+i)) for i in range(n)]).astype('f')
    return np.stack([w,w*0,w*0],1)

def gpu(x,dtype=th.float32):
    return th.as_tensor(x,device='cuda',dtype=dtype)

@cache
def kernel(name):
    prop = th.cuda.get_device_properties(0)
    th.cuda.set_per_process_memory_fraction(min(.5,6*2**30/prop.total_memory))
    print('torch',th.__version__,th.version.cuda,prop.name,th.get_num_threads(),name)
    th.cuda.manual_seed(DEV+999)
    return th.cuda._compile_kernel((HERE/name).read_text(),'backward')

def gradient(op,x,w,*more):
    n,a,d = w.shape
    assert x.shape==(n,1024,10) and d==432
    assert all(t.is_cuda and t.dtype==th.float and t.is_contiguous() for t in (x,w))
    tmp = th.empty(n,a,64,27,16,device='cuda')
    op(grid=(64,n*a,1),block=(256,1,1),args=[x,w,tmp,a,*more])
    g = tmp.sum(2)
    return th.cat((g[:,:,0],g[:,:,1:17].mT.flatten(2),g[:,:,17:].flatten(2)),2)

class Trainer:
    def setup(self):
        self.op = kernel('grad.cu')

    def __init__(self,n,arms=('N',)):
        self.n,self.arms,self.a = n,arms,len(arms)
        self.setup()
        self.w,self.m,self.v = th.zeros(3,n,self.a,432,device='cuda').unbind()
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        t = np.arange(2**18,dtype=float)
        lr = rate(t)
        self.rates = gpu(np.stack((1-lr*.001,lr/(1-.9**(t+1)),1/np.sqrt(1-.999**(t+1))),1))
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(3):
                self.step()
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph,stream=stream):
            self.x = self.step()
        self.event = th.cuda.Event(blocking=True)

    def gradients(self,x):
        return gradient(self.op,x,self.w)

    def step(self):
        x = th.randn(self.n,B,10,device='cuda')
        g = self.gradients(x)
        decay,alpha,inv = self.rates.index_select(0,self.t)[0].unbind()
        self.m.lerp_(g,.1)
        self.v.mul_(.999).addcmul_(g,g,value=.001)
        step = alpha*self.m/(self.v.sqrt()*inv+1e-8)
        self.apply(decay,step)
        self.t.add_(1)
        return x

    def apply(self,decay,step):
        self.w.mul_(decay).sub_(step)

    def reset(self,state,age,key):
        s = gpu(state)
        assert s.shape==(self.n,3,432)
        for block,src in zip((self.w,self.m,self.v),s.unbind(1)):
            block.copy_(src[:,None])
        self.t.fill_(age)
        th.cuda.manual_seed(key)

    def advance(self,steps):
        for start in range(0,steps,128):
            for _ in range(min(steps-start,128)):
                self.graph.replay()
            self.event.record()
            self.event.synchronize()

    def state(self):
        return th.stack((self.w,self.m,self.v),2).cpu().numpy()

    def probe(self):
        return self.x[:,[0,511,1023]].cpu().numpy()

def usage():
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mem = th.cuda.max_memory_reserved()/2**20
    print('peak RSS and CUDA reserved MiB',rss,mem)
    assert rss<3456 and mem<6700

def pilot():
    n=3
    c=Trainer(n)
    s=initial(DEV,n)
    c.reset(s,0,DEV+40)
    c.advance(128)
    prev=c.state()[:,0]
    c.advance(1)
    x=c.x.cpu()
    g=gradient(c.op,c.x,gpu(np.ascontiguousarray(prev[:,None,0]))).cpu().numpy()
    for i in range(n):
        net=zoo.initialize(DEV+i)
        th.nn.utils.vector_to_parameters(th.tensor(prev[i,0]),net.parameters())
        _,h=net[0](x[i,:,:,None])
        y=x[i].sort(dim=1,stable=True).indices[:,-2]
        th.nn.functional.cross_entropy(net[1](h[0]),y).backward()
        ref=th.cat([p.grad.flatten() for p in net.parameters()]).numpy()
        print('CE gradient discrepancy',abs(ref-g[i,0]).max())
        np.testing.assert_allclose(g[i,0],ref,rtol=1e-4,atol=3e-6)
    v=Trainer(n,('N','N','N'))
    v.reset(s,0,DEV+40)
    v.advance(129)
    np.testing.assert_array_equal(v.state(),np.repeat(c.state(),3,1))
    np.testing.assert_array_equal(v.probe(),c.probe())
    print('CE, graph, paired RNG ok')

def prefix(dev=False):
    n=24 if dev else GROUP
    c=Trainer(n)
    for j in range(1 if dev else N//n):
        tic=monotonic()
        c.reset(initial(DEV if dev else START+n*j,n),0,DEV+50 if dev else START+1000+j)
        last=0
        for age in AGES:
            c.advance(age-last)
            assert c.t.item()==age
            s=c.state()[:,0]
            assert np.isfinite(s).all()
            save(('dev' if dev else 'base')+f'{j}_{age}',s=s,x=c.probe())
            print('prefix',age,j,'elapsed',monotonic()-tic)
            last=age

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='pilot':
        pilot()
    else:
        assert mode in ('dev','base')
        prefix(mode=='dev')
    usage()
