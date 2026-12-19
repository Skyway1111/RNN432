"""Independent native Torch replay of record panels and interventions."""
import sys
import os
import torch as th
from common import *
from az.zoo import initialize,flat
from probe import Panel,probe,choice,strength
from risk import change
from score import ARMS,AFTER

th.set_num_threads(1)
th.set_num_interop_threads(1)


def legacy():
    panel = [Panel(4096,s) for s in (936202,936203)]
    w = zoo(2,1048576)
    j,I,g = select(w)
    sites = np.r_[j,I,10,11,8,12]
    rows = [probe(w,sites,q) for q in panel]
    col = lambda key:np.mean([d[key] for d in rows])
    result = [g,col('D'),col('G1'),col('zGain')/col('D'),col('L')/col('D'),col('J')/col('D')]
    truth = [104.042817,16.313982,.005659,.141099,.007636,.711374]
    print('0131793 s2 rederived A D G1 Z/D L/D J/D',*result)
    np.testing.assert_allclose(result,truth,atol=5.1e-7,rtol=0.)


def replay(w,ix,q,x):
    net = initialize(0).double()
    with th.no_grad():
        for p,v in zip(net.parameters(),unpack(w)):
            p.copy_(th.as_tensor(v).view_as(p))
        np.testing.assert_array_equal(flat(net),w)
        rnn,out = net
        wi,r,o = list(net.parameters())
        wi = wi[:,0]
        mass = th.from_numpy(q.p)
        # Explicit complete sequences in each of eight cases, no prefix caching.
        ends = [np.stack([a[:,0],b[:,1]],1) for a in (q.lo,q.hi) for b in (q.lo,q.hi)]
        xs = np.stack([np.concatenate((q.x[:,i],e),1) for i in range(2) for e in ends],1)
        t = th.tensor(xs)
        y = t.argsort(-1)[:,:,-2]
        np.testing.assert_array_equal(y.view(-1,2,4).numpy(),q.y)
        h = rnn(t.view(-1,10,1))[0].view(len(t),2,4,10,16)
        z = out(h[:,:,:,-1])
        win = z.topk(2,dim=-1)
        ok = (win.indices[...,0]==y.view(-1,2,4)) & (win.values[...,0]>win.values[...,1])
        a,b = th.tensor(q.a),th.tensor(q.b)
        m = th.arange(len(t))
        def mean(v):
            return (v.double().reshape(len(t),-1).mean(1)*mass).sum().item()
        def G(z):
            f = z[m,:,:,a]-z[m,:,:,b]
            return mean(.5*(f[:,0,1]+f[:,1,0]-f[:,1,1]-f[:,0,0]))
        g0,g1 = G(z[:,:,:2]),G(z[:,:,2:])
        l,h = h[:,:,0,8],h[:,:,2,8]
        dl,dh = (l[:,0]-l[:,1])/2,(h[:,0]-h[:,1])/2
        small = th.minimum(dl.abs(),dh.abs())*dl.sign()
        unit = th.tensor([1.,-1.])[None,:,None]
        suffix = th.tensor(np.stack([q.lo[:,1],q.hi[:,1]],1))[:,:,None]
        def finish(state):
            n = len(state)
            a = state[:, :,None].expand(-1,2,2,-1).contiguous().view(1,-1,16)
            b = suffix[:,None].expand(-1,2,2,-1).contiguous().view(-1,1,1)
            return out(rnn(b,a)[1].view(n,2,2,16))
        def reset(x):
            return G(finish(x.mean(1,True)+unit*small[:,None]))
        d = dl-small
        high = finish(h)
        th.testing.assert_close(high,z[:,:,2:],atol=5e-11,rtol=1e-10)
        j,I = int(ix[0]),ix[1:4].copy()
        def swap(state):
            # Recompute only chosen outputs' preactivations directly using donor source.
            replacement = state.clone()
            replacement[:,:,j] += l[:,:,j]-h[:,:,j]
            v = (state@r.T)[:,:,None]+suffix[:,None]*wi
            patch = (replacement@r.T)[:,:,None]+suffix[:,None]*wi
            v[:,:,:,I] = patch[:,:,:,I]
            return v.relu()
        gate = swap(h)
        weights = o[:8].var(0,correction=0)*wi.square()
        clean = (h@r.T)[:,:,None]+suffix[:,None]*wi
        true = (gate[:,:,0]>0) & (clean[:,:,0]<=0)
        v = mean((true*weights).sum(2)/weights.sum())
        def opened_by_negative_edges(matrix):
            change = (h-l).relu()@(-matrix).relu().T
            off = clean[:,:,0]<=0
            return mean(((off & (clean[:,:,0]+change>0))*weights).sum(2)/weights.sum())
        other = r.clone()
        other[I,j] = 0
        diff = []
        for sign in (1,-1):
            put = h+d.abs()[:,None]+sign*unit*d[:,None]
            diff.append((G(finish(put)),G(out(swap(put)))))
        L,J = (np.array(diff[0])-np.array(diff[1]))/2
        orig = probe(w,ix,q)
        calc = dict(D=g0-g1,G0=g0,G1=g1,erase=g0-g1-reset(l)+reset(h),six=mean(ok[:,:,:3].all(2).all(1)),
                    LL=mean(ok[:,:,0]),LH=mean(ok[:,:,1]),HL=mean(ok[:,:,2]),HH=mean(ok[:,:,3]),
                    V=v,allV=opened_by_negative_edges(r),otherV=opened_by_negative_edges(other),
                    L=L,J=J-L,zGain=G(out(gate))-g1)
        # Torch topk chooses among ties differently than first-index argmax.
        ei = th.tensor(x)
        scores = out(rnn(ei[...,None])[1][0])
        pred = scores.argmax(1)
        yy = ei.argsort(1)[:,-2]
        a2,p = choice(w,x)
        np.testing.assert_array_equal(p,pred.numpy())
        vv = scores.topk(2,dim=1).values
        strict = ((pred==yy)&(vv[:,0]>vv[:,1])).double().mean().item()
        errors = [abs(calc[k]-orig[k]) for k in calc]+[abs(strict-a2['acc'])]
        assert max(errors)<1e-9,(errors,calc)
        return max(errors),len(errors)


def test(data):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    q = Panel(256,1710020)
    x = np.random.default_rng(1710021).normal(size=(2048,10))
    rng = np.random.default_rng(1710022)
    peak,checks,ge = 0.,0,0.
    for num,(w,ix) in enumerate(data):
        error,n = replay(w.astype(float),ix,q,x)
        peak = max(peak,error)
        checks += n
        perm = rng.permutation(16)
        scale = 2.**rng.uniform(-5,5,16)
        v = change(w,scale,perm)
        new = np.argsort(perm)[ix]
        xs = probe(w,ix,q)
        ys = probe(v,new,q)
        for k in xs:
            if k in ('Vauto','Jauto') and select(w).gain==0:
                continue
            ge = max(ge,abs(xs[k]-ys[k]))
        for k in ['A','Y','fixed','q','qlog','all','elseQ','pol']:
            ge = max(ge,abs(strength(w,ix)[k]-strength(v,new)[k]))
    assert ge<1e-8,ge
    print('Independent Torch: 256*8 complete sequences + masked gates, prefix boosts, iid 2048',
          num+1,'models',checks,'comparisons max abs',peak,'permutation/reciprocal max',ge)


def dev():
    ix = np.array([15,0,3,6,10,11,8,12])
    for k in (0,1,2,3,4):
        for t in (8192,32768,65536,131072,1048576):
            yield zoo(k,t),ix


if __name__=='__main__':
    legacy()
    test(dev())
