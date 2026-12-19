"""Live paired hard-label forks. Jointly trained J and donor-only E/F/V copy N's input and readout."""
import resource
from functools import cache
from time import monotonic
import torch as t
from az.zoo import initialize,flat
from spec import *

t.set_num_threads(1)
t.set_num_interop_threads(1)


def init(d,first,count):
    z = np.stack([flat(initialize(i,(d,NS[d]))) for i in range(first,first+count)]).astype('f')
    z = np.concatenate((z,z[:,d:d+d*d]),1)
    return np.stack((z,np.zeros_like(z),np.zeros_like(z)),1)


@cache
def kernel(d):
    t.cuda.set_per_process_memory_fraction(.22)
    print('Torch/device',t.__version__,t.version.cuda,t.cuda.get_device_name(),d,NS[d])
    src = f'#define D {d}\n#define N {NS[d]}\n'+(HERE/'split.cu').read_text()
    return t.cuda._compile_kernel(src,'backward')


def gradient(op,x,w,cuts):
    g,a,q = w.shape
    assert x.shape[:2]==(g,B) and cuts.shape==(g,a)
    assert x.dtype==w.dtype==t.float and cuts.dtype==t.int32
    assert all(y.is_contiguous() and y.is_cuda for y in (x,w,cuts))
    partial = t.empty(g,a,64,q,device='cuda')
    d, = (j for j in NS if q==sum(dimensions(j)))
    assert x.shape[-1]==NS[d]
    op(grid=(64,g*a,1),block=(d*16,1,1),args=[x,w,cuts,partial,a])
    return partial.sum(2)


def dot(x,y):
    return (x*y).sum(-1)


def cos(x,y):
    return dot(x,y)/(x.norm(dim=-1)*y.norm(dim=-1)).clamp_min(1e-30)


def pressure(history):
    # Raw, pre-routing. Forward lags compare e_t with f_{t+k}.
    e,f = history.double().unbind(-2)
    lag = lambda x,y,k: cos(x[:-k],y[k:]).mean(0) if k<len(x) else t.zeros_like(x[0,...,0])
    (a,b),(c,h) = e.chunk(2),f.chunk(2)
    cross = .5*(cos(a.sum(0),h.sum(0))+cos(b.sum(0),c.sum(0)))
    return t.stack((cos(e.sum(0),f.sum(0)),cos(e,f).mean(0),
        *(.5*(lag(e,f,k)+lag(f,e,k)) for k in (1,4,16)),lag(e,f,4),lag(f,e,4),cross),-1)


class Chain:
    def __init__(self,d,arms,group=GROUP):
        self.d,self.n,self.g,self.a,self.names = d,NS[d],group,len(arms),arms
        self.op = kernel(d)
        self.sizes = dimensions(d)
        q = sum(self.sizes)
        self.w,self.m,self.v = t.zeros(3,group,self.a,q,device='cuda').unbind()
        self.t = t.zeros(1,dtype=t.long,device='cuda')
        self.rates = t.tensor(schedule(d),device='cuda')
        self.cuts = t.tensor([[self.n-1-(s=='D') for s in arms]]*group,dtype=t.int32,device='cuda')
        self.live = arms==ARMS
        if self.live:
            self.ce = t.tensor([1,0,0,.5,0,1,0,0,0,0,0,0,0],device='cuda').reshape(1,-1,1)
            self.cf = t.tensor([1,0,0,.5,0,0,1,0,0,0,0,0,0],device='cuda').reshape(1,-1,1)
            self.zeros = t.zeros(group,self.a,2,4,dtype=t.long,device='cuda')
            self.history = t.zeros(128,group,2,2,d*d,device='cuda')
            self.stats = t.zeros(group,self.a,4,4,dtype=t.double,device='cuda')
            self.errors = t.zeros(3,4,dtype=t.double,device='cuda')
        if arms==PREDS:
            self.fork = self.w[:,:1].clone()
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                self.step()
        t.cuda.current_stream().wait_stream(stream)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph,stream=stream):
            self.step()
        self.event = t.cuda.Event(blocking=True)

    def split(self,x):
        return x.split(self.sizes,-1)

    def predict(self):
        # Conditional forecasts for J, shared N input and readout. No access to any altered model.
        w0 = self.w[:,:1]
        ww = t.cat((w0,self.fork),1)
        cuts = self.cuts[:,:2].contiguous()
        a,e,o,f = self.split(gradient(self.op,self.x,ww,cuts))
        r = e[:,:1]+f[:,:1]
        g,d,n = self.g,self.d,self.n
        wi,wh,wo,_ = self.split(w0[:,0])
        wh,wo = wh.view(g,d,d),wo.view(g,n,d)
        _,de,_,df = self.split(self.w[:,1:4]-w0)
        de,df = de.reshape(-1,d,d),df.reshape(-1,d,d)
        # All three paths use a linearization on the current ordinary minibatch.
        def repeat(x):
            return x.repeat_interleave(3,dim=0)
        rt = repeat(wh)
        h = [(self.x[:,:,0,None]*wi[:,None]).relu()]
        z = t.zeros(g*3,B,d,device='cuda')
        for i in range(1,n):
            dr = df if i==n-1 else de
            v = t.bmm(h[-1],wh.mT)+self.x[:,:,i,None]*wi[:,None]
            z = (t.bmm(z,rt.mT)+t.bmm(repeat(h[-1]),dr.mT))*repeat(v>0)
            h.append(v.relu())
        p = t.bmm(h[-1],wo.mT).softmax(-1)
        dz = t.bmm(z,repeat(wo).mT).view(g,3,B,n)
        fb = p[:,None]*(dz-(p[:,None]*dz).sum(-1,keepdim=True))
        fb[:,1] = (dz[:,1]-dz[:,1].mean(-1,keepdim=True))/n
        v = t.bmm(fb.view(-1,B,n),repeat(wo))/B
        be = t.zeros_like(de)
        for j in range(n-1,0,-1):
            v = v*repeat(h[j]>0)
            mat = t.bmm(v.mT,repeat(h[j-1]))
            if j==n-1:
                bf = mat
            else:
                be += mat
            v = t.bmm(v,rt)
        # Z retains only the Rayleigh quotient of the softmax feedback in its own direction.
        def last(x):
            return x.view(g,3,-1)[:,2]
        ridge = (dot(last(de),last(be))+dot(last(df),last(bf)))/(
            dot(last(de),last(de))+dot(last(df),last(df))).clamp_min(1e-30)
        def combine(raw,hess,disp):
            z = t.cat((hess.view(g,3,-1)[:,:2],(ridge[:,None]*last(disp))[:,None]),1)
            return t.cat((r,raw[:,:1]+z,raw[:,1:],raw[:,:1]),1)
        return a[:,:1].expand(-1,self.a,-1),combine(e,be,de),o[:,:1].expand(-1,self.a,-1),combine(f,bf,df)

    def route(self):
        if self.names==PREDS:
            return self.predict()
        # V has no feedback. Use N for the whole gradient to avoid overflow on its unused channels.
        src = t.cat((self.w[:,:-1],self.w[:,:1]),1) if self.live else self.w
        a,e,o,f = self.split(gradient(self.op,self.x,src,self.cuts))
        if not self.live:
            assert self.names==('N',)
            r = e+f
            return a,r,o,r
        h = t.stack((e[:,0:3:2],f[:,0:3:2]),2)
        self.history.index_copy_(0,self.t%128,h[None])
        return a,e+self.ce*f,o,f+self.cf*e

    def step(self):
        self.x = t.randn(self.g,B,self.n,device='cuda')
        z = self.route()
        if self.live or self.names==PREDS:
            z = self.pack(z,0)
        else:
            z = t.cat(z,-1)
        _,decay,alpha,inv = self.rates.index_select(0,self.t)[0].unbind()
        self.m.lerp_(z,.1)
        self.v.mul_(.999).addcmul_(z,z,value=.001)
        step = (alpha*self.m)/(self.v.sqrt()*inv+1e-8)
        if self.live or self.names==PREDS:
            step = self.pack(self.split(step),2)
        self.w.mul_(decay)
        if self.live:
            old = self.w.clone()
        self.w.sub_(step)
        if self.live:
            actual = t.stack([p.norm(dim=-1) for p in self.split(old-self.w)],-1)
            err = (actual[:,2:]-actual[:,:1]).abs()/actual[:,:1].clamp_min(1e-30)
            err[:,self.names.index('G')-2].zero_()
            self.errors[2].copy_(t.maximum(self.errors[2],err.amax((0,1))))
        if self.live or self.names==PREDS:
            a,e,o,f = self.split(self.w)
            j = self.names.index('J') if self.live else 1
            for y in (a,o):
                y[:,j:].copy_(y[:,:1])
            if self.live:
                e[:,self.names.index('F')].copy_(e[:,0])
                f[:,self.names.index('E')].copy_(f[:,0])
        self.t.add_(1)

    def pack(self,z,stage):
        # Each block receives a separate multiplier. The two R copies both match N.R.
        lengths = t.stack([p.norm(dim=-1) for p in z],-1)
        scale = lengths[:,:1]/lengths.clamp_min(1e-30)
        scale[:,0].fill_(1)
        if self.live:
            scale[:,1].fill_(1)
            skip = self.names.index('L' if stage==0 else 'G')
            scale[:,skip].fill_(1)
        out = [p*s[...,None] for p,s in zip(z,scale.unbind(-1))]
        if self.live:
            new = t.stack([p.norm(dim=-1) for p in out],-1)
            self.stats[:,:,stage].add_(lengths.square())
            self.stats[:,:,stage+1].add_(new.square())
            err = (new[:,2:]-new[:,:1]).abs()/new[:,:1].clamp_min(1e-30)
            err[:,skip-2].zero_()
            i = stage//2
            missing = (lengths==0)&(lengths[:,:1]>0)
            missing[:,:2].fill_(False)
            missing[:,skip].fill_(False)
            self.zeros[:,:,i].add_(missing)
            err.masked_fill_(missing[:,2:],0)
            self.errors[i].copy_(t.maximum(self.errors[i],err.amax((0,1))))
        return t.cat(out,-1)

    def reset(self,state,age,key):
        src = t.as_tensor(state,device='cuda')
        assert src.shape==(self.g,3,self.w.shape[-1])
        for x,y in zip((self.w,self.m,self.v),src.unbind(1)):
            x.copy_(y[:,None])
        self.t.fill_(age)
        if self.live:
            self.zeros.zero_()
            self.history.zero_()
            self.stats.zero_()
            self.errors.zero_()
        if self.names==PREDS:
            self.fork.copy_(self.w[:,:1])
        t.cuda.manual_seed(key)

    def advance(self,k):
        for j in range(0,k,128):
            for _ in range(min(k-j,128)):
                self.graph.replay()
            self.event.record()
            self.event.synchronize()

    def frames(self,age,grid):
        out,probe,stats,alignment = [],[],[],[]
        done = 0
        for k in grid:
            self.advance(k-done)
            assert self.t.item()==age+k
            out.append(self.w.clone())
            probe.append(self.x[:,[0,511,1023]].clone())
            if self.live:
                stats.append(self.stats.clone())
                alignment.append(pressure(self.history[:min(k,128)]))
            done = k
        result = dict(w=t.stack(out,1),x=t.stack(probe,1))
        if self.live:
            result.update(stats=t.stack(stats,1),align=t.stack(alignment,1),errors=self.errors.clone(),zeros=self.zeros.clone())
        return {k:v.cpu().numpy() for k,v in result.items()}

    def state(self):
        return t.stack((self.w,self.m,self.v),2).cpu().numpy()


def resources():
    t.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mem = t.cuda.max_memory_reserved()/2**20
    print('Peak RSS, CUDA reserved MiB',rss,mem)
    assert rss<3700 and mem<3900
