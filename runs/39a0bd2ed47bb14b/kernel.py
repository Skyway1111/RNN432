"""Batch 1024, exact FP32 arithmetic (no TF32). Direct per-use R gradients."""
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch as th
from torch.nn.functional import cross_entropy

from common import *
from az.zoo import initialize,flat


def setup():
    assert th.cuda.is_available()
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.75,6*2**30/th.cuda.get_device_properties(0).total_memory))
    print(th.__version__,th.version.cuda,th.cuda.get_device_name(),th.get_num_threads())
    return th.cuda._compile_kernel((HERE/'grad.cu').read_text(),'backward')


def backward(kernel,x,w,ids,variants):
    b = len(w)
    assert w.shape==(b,432) and ids.shape==(b,2) and x.shape==(b//variants,1024,10)
    assert b%variants==0 and all(v.is_cuda and v.is_contiguous() for v in (x,w,ids))
    assert x.dtype==w.dtype==th.float32 and ids.dtype==th.int32
    tmp = th.empty((b,64,30,16),device='cuda')
    kernel(grid=(64,b,1),block=(256,1,1),args=[x,w,ids,tmp,variants])
    p = tmp.sum(1)
    g = th.cat((p[:,0],p[:,1:17].transpose(1,2).flatten(1),p[:,17:27].flatten(1)),1)
    return g,p[:,27:]


def untied(x,w,j,mode):
    a,r,o = [v.detach().clone().requires_grad_() for v in (w[:16],w[16:272].view(16,16),w[272:].view(10,16))]
    h = th.relu(x[:,:1]*a)
    src,pre = [],[]
    for t in range(1,10):
        src.append(h[:,j])
        pre.append(h@r.T+x[:,t:t+1]*a)
        h = pre[-1].relu()
    y = x.argsort(dim=1,stable=True)[:,-2]
    loss = cross_entropy(h@o.T,y,reduction='sum')
    *grads, = th.autograd.grad(loss,[a,r,o,*pre])
    g = th.cat([v.flatten() for v in grads[:3]])/1024
    use = th.stack(src,1)[...,None].detach()*th.stack(grads[3:],1)
    rec = th.diff(th.nn.functional.pad(x[:,:9],(1,0)).cummax(1).values,dim=1)>0
    if mode==1:
        rec = rec.view(512,2,9).flip(1).view(1024,9)
    if mode==2:
        rec = ~rec
    if mode==3:
        rec[:,1:] = False
    if mode==4:
        rec[:,:8] = False
    if mode==5:
        rec[:,[0,8]] = False
    if mode>=6:
        prev = th.nn.functional.pad(x[:,:8],(1,0)).cummax(1).values
        small = th.erfc(x[:,:9]/2**.5)>=.5*th.erfc(prev/2**.5)
        rec &= small if mode==6 else ~small
    keep = use*(~rec[...,None])
    compare = use.sum((0,1))/1024
    th.testing.assert_close(compare,g[16:272].view(16,16)[:,j],atol=3e-6,rtol=2e-5)
    return g,th.stack([keep,use.square(),keep.square()]).sum((1,2))/1024


def precheck():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    rng = th.Generator().manual_seed(PILOT)
    x = th.randn(1024,10,dtype=th.float64,generator=rng)
    for k in range(5):
        net = initialize(k).double()
        w = th.from_numpy(flat(net))
        np.testing.assert_array_equal(w.numpy(),zoo(k,0))
        h = net[0](x[...,None])[1][0]
        grads = th.autograd.grad(cross_entropy(net[1](h),x.argsort(1)[:,-2]),tuple(net.parameters()))
        g = th.cat([a.flatten() for a in grads])
        for m in range(8):
            v,_ = untied(x,w,7,m)
            th.testing.assert_close(v,g,atol=2e-14,rtol=0)
    rates = np.array([.01*min(1.,t/16384)*max(.01,.01**(2*t/2**20)) for t in T],'f')
    np.testing.assert_array_equal(rates,RATES)
    print('5 stock initializations, 40 autograd and schedule checks passed')


def pilot():
    kernel = setup()
    th.cuda.manual_seed(PILOT)
    x = th.randn(8,1024,10,device='cuda')
    w = np.stack([zoo(i%5,0 if i<16 else 8192 if i<32 else 32768) for i in range(48)])
    ids = [(i%16,i%8) for i in range(len(w))]
    W = th.tensor(w,dtype=th.float32,device='cuda')
    K = th.tensor(ids,dtype=th.int32,device='cuda')
    g,d = backward(kernel,x,W,K,6)
    vals = []
    for k,(j,m) in enumerate(ids):
        h,e = untied(x[k//6],W[k],j,m)
        err = th.stack([(g[k]-h).abs().max(),(h-g[k]).norm()/h.norm(),
                        (d[k]-e).abs().max(),(d[k]-e).norm()/e.norm().clamp_min(1e-7)])
        vals.append(err)
    v = th.stack(vals).cpu().numpy()
    for i,part in enumerate(np.split(v,3)):
        print('max abs/rel errors W, stats',i,part.max(0),'median',np.median(part,0))
    assert v[:16,1].max()<1e-5
    assert v[16:,1].max()<.1
    for groups in (1,2,4,8,16,32,64):
        b = groups
        w = W[:1].repeat(b,1)
        ids = K[:1].repeat(b,1)
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            def step():
                x = th.randn(b,1024,10,device='cuda')
                backward(kernel,x,w,ids,1)
            step()
            g = th.cuda.CUDAGraph()
            with th.cuda.graph(g,stream=stream):
                step()
            for _ in range(32):
                g.replay()
            th.cuda.synchronize()
            st = time.monotonic()
            for _ in range(1024):
                g.replay()
            th.cuda.synchronize()
            print(groups,'us/update',1e6*(time.monotonic()-st)/1024/b)


if __name__=='__main__':
    precheck() if sys.argv[1]=='check' else pilot()
