"""Batched stock BPTT and AdamW on shared draws. CUDA kernel adapted from fce6711."""
import os
import resource
import sys
from time import monotonic

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch as th

from az.zoo import checkpoint, flat, initialize
from design import *

th.set_num_threads(1)
th.set_num_interop_threads(1)
TIME = np.arange(END,dtype=float)
LR = (.01*np.minimum(1,TIME/16384)*np.maximum(.01,.01**(2*TIME/2**20))).astype('f')


def init(s,n):
    w = np.stack([flat(initialize(k)) for k in range(s,s+n)]).astype('f')
    return np.stack((w,w*0,w*0),1)


@cache
def compile_grad():
    assert th.cuda.is_available()
    th.cuda.set_per_process_memory_fraction(min(.6,5*2**30/th.cuda.get_device_properties(0).total_memory))
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True
    print(th.__version__,th.version.cuda,th.cuda.get_device_name(),th.get_num_threads())
    return th.cuda._compile_kernel((HERE/'grad.cu').read_text(),'backward')


def grad(kernel,x,w,target):
    n,b = len(x),len(w)
    assert b%n==0 and x.shape==(n,1024,10) and target.shape==(b,10,10) and w.shape==(b,432)
    assert all(z.is_cuda and z.is_contiguous() and z.dtype==th.float32 for z in (x,w,target))
    tmp = th.empty((b,64,27,16),device='cuda')
    kernel(grid=(64,b,1),block=(256,1,1),args=[x,w,target,tmp,b//n])
    p = tmp.sum(1)
    return th.cat((p[:,0],p[:,1:17].transpose(1,2).flatten(1),p[:,17:].flatten(1)),1)


class Chain:
    def __init__(self,n,a,measure=False):
        self.n,self.a = n,a
        self.measure = measure
        self.kernel = compile_grad()
        self.w = th.nn.Parameter(th.zeros(n*a,432,device='cuda'))
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        self.lr = th.zeros(1,device='cuda')
        self.rates = th.tensor(LR,device='cuda')
        self.label = th.eye(10,device='cuda').repeat(n*a,1,1)
        self.distance = th.zeros(n*a,4,device='cuda',dtype=th.float64)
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
        self.caught = th.cuda.Event(blocking=True)

    def step(self):
        self.lr.copy_(self.rates.gather(0,self.t))
        self.x = th.randn(self.n,1024,10,device='cuda')
        p = self.w.detach()
        g = grad(self.kernel,self.x,p,self.label)
        if self.measure:
            old = p.clone()
        self.w.grad = g
        self.opt.step()
        if self.measure:
            step = p-old
            self.distance.add_(th.stack((step.norm(dim=1),step[:,16:272].norm(dim=1),
                                        g.norm(dim=1),g[:,16:272].norm(dim=1)),1))
        self.t.add_(1)

    def start(self,state,t,seed,label=None,reset=False):
        src = th.as_tensor(state,device='cuda')
        if src.ndim==3:
            src = src[:,None].expand(-1,self.a,-1,-1)
        assert src.shape==(self.n,self.a,3,432) and src.dtype==th.float32
        if label is None:
            self.label.copy_(th.eye(10,device='cuda'))
        else:
            assert label.shape==(self.n,self.a,10,10)
            self.label.copy_(th.as_tensor(label,device='cuda').reshape(-1,10,10))
        self.t.fill_(t)
        self.offset = t if reset else 0
        self.distance.zero_()
        st = self.opt.state[self.w]
        st['step'].fill_(t-self.offset)
        for z,q in zip((self.w.detach(),st['exp_avg'],st['exp_avg_sq']),src.reshape(-1,3,432).unbind(1)):
            z.copy_(q)
        th.cuda.manual_seed(seed)

    def advance(self,count):
        for k in range(0,count,256):
            for _ in range(min(count-k,256)):
                self.graph.replay()
            self.caught.record()
            self.caught.synchronize()

    def state(self):
        st = self.opt.state[self.w]
        t = self.t.item()
        assert st['step'].item()==t-self.offset and self.lr.item()==LR[t-1]
        s = th.stack((self.w.detach(),st['exp_avg'],st['exp_avg_sq']),1)
        result = s.reshape(self.n,self.a,3,432).cpu().numpy()
        assert np.isfinite(result).all()
        return result

    def frames(self,grid):
        out,inputs = [],[]
        t = self.t.item()
        for age in grid:
            assert age>t
            self.advance(age-t)
            out.append(self.w.detach().reshape(self.n,self.a,432).clone())
            inputs.append(self.x[:,[0,511,1023]].clone())
            t = age
        w = th.stack(out,2).cpu().numpy()
        x = th.stack(inputs,1).cpu().numpy()
        assert self.t.item()==grid[-1] and np.isfinite(w).all()
        return w,x


def stock_grad(x,w,t):
    # Separate CPU PyTorch RNN and high precision log likelihood.
    net = initialize(0).double()
    th.nn.utils.vector_to_parameters(th.tensor(w,dtype=th.double),net.parameters())
    x = th.as_tensor(x,dtype=th.double)
    y = x.sort(dim=1,stable=True).indices[:,-2]
    h = net[0](x[...,None])[1][0]
    logits = net[1](h)
    target = th.as_tensor(t,dtype=th.double)[y]
    loss = th.nn.functional.cross_entropy(logits,target)
    return th.cat([g.flatten() for g in th.autograd.grad(loss,tuple(net.parameters()))]).numpy()


def precheck():
    check()
    for s in range(5):
        z = checkpoint(s,0)
        np.testing.assert_array_equal(init(s,1)[0,0],np.concatenate([a.ravel() for a in z]))
    np.testing.assert_array_equal(LR,np.array([.01*min(1.,t/16384)*max(.01,.01**(2*t/2**20)) for t in range(END)],'f'))
    x = np.random.default_rng(1899981).normal(size=(1024,10))
    x[:4] = np.array([0.,1.,-1.,2.])[:,None]
    w = init(2,1)[0,0]
    tr = labels(np.stack([codes(1899983)]))[0]
    g = np.stack([stock_grad(x,w,t) for t in tr])
    assert np.max(np.abs(g[5:9]-(1-W)*g[:1]-W*g[1:5]))<5e-8
    print('Checked stock initializations, all rates, mixture gradients')


def verify(tr,clock=0):
    n,a = tr.n,tr.a
    seed = 1899950
    s = init(1899900,n)
    label = labels(np.stack([codes(1899930+i) for i in range(n)]))[:,:a]
    tr.start(s,clock,seed,label)
    tr.advance(1)
    x = tr.x.cpu().numpy()
    g = tr.w.grad.cpu().numpy().reshape(n,a,432)
    oracle = np.stack([stock_grad(x[0],s[0,0],t) for t in label[0]])
    rg = np.linalg.norm(g[0]-oracle,axis=1)/np.linalg.norm(oracle,axis=1)
    assert rg.max()<1e-5,rg
    v,m,q = s.astype(float).transpose(1,0,2)[:, :, None]
    m = .9*m+.1*g.astype(float)
    q = .999*q+.001*g.astype(float)**2
    w = v-LR[clock]*(.001*v+m/(1-.9**(clock+1))/(np.sqrt(q/(1-.999**(clock+1)))+1e-8))
    obs = tr.state()
    err = np.max(abs(obs-np.stack([w,m,q],2)),axis=(0,1,3))
    print('at',clock,'relative gradient vs CPU FP64, max abs state errors',rg.max(),err)
    assert err.max()<1e-5


def pilot():
    n = 8
    seed = 1899950
    src = init(1899900,n)
    label = labels(np.stack([codes(1899930+i) for i in range(n)]))
    prefix = Chain(n,13,True)
    for t in (0,512,1024,16383,END-1):
        verify(prefix,t)
    prefix.start(src,0,seed,label)
    prefix.advance(CUT)
    cut = prefix.state()
    probe = prefix.x.clone()
    prefix.start(src,0,seed,label)
    prefix.advance(CUT)
    np.testing.assert_array_equal(prefix.state(),cut)
    assert th.equal(probe,prefix.x)
    solo = Chain(n,1)
    solo.start(src,0,seed)
    solo.advance(CUT)
    assert th.equal(probe,solo.x)
    np.testing.assert_array_equal(solo.state()[:,0],cut[:,0])
    print('1024 updates, uninterrupted native equals paired, replay exactly matches')
    for arms in (8,13,17,25):
        s = cut[:,np.arange(arms)%13].copy()
        tr = Chain(n,arms)
        tr.start(s,CUT,seed+1)
        st = monotonic()
        w,x = tr.frames([CUT+64,CUT+4096])
        sec = monotonic()-st
        print(arms,'arms',n,'starts 4096 steps, seconds and us/model/update',sec,sec*1e6/n/arms/4096)
        if arms==8:
            ref = w[:,0]
            refx = x
        np.testing.assert_array_equal(w[:,0],ref)
        np.testing.assert_array_equal(x,refx)
    print('identical continuation across arm counts')
    k = compile_grad()
    x = th.randn(4,1024,10,device='cuda')
    x[:,:8] = x[:,:8,:1].clone()
    for t in (0,1024,16384,65536):
        w = np.stack([np.concatenate([p.ravel() for p in checkpoint(i,t*1024)]) for i in range(4)]).astype('f')
        truth = np.stack([stock_grad(v.cpu().numpy(),p,y) for v,p,y in zip(x,w,label[0,[0,1,5,9]])])
        compare = grad(k,x,th.tensor(w,device='cuda'),th.tensor(label[0,[0,1,5,9]],device='cuda')).cpu().numpy()
        err = np.linalg.norm(compare-truth,axis=1)/np.linalg.norm(truth,axis=1)
        print('archive',t,'relative gradient errors incl ties',err)
        assert max(err)<.04


def resources():
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mb = th.cuda.max_memory_reserved()/2**20
    print('peak RSS and CUDA reserved MiB',rss,mb)
    assert rss<3200 and mb<6144


if __name__=='__main__':
    if sys.argv[1]=='check':
        precheck()
    else:
        assert sys.argv[1]=='pilot'
        pilot()
        resources()
