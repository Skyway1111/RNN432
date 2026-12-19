"""Independent CPU double recount using the native recurrent layer and full sequences."""
import sys
import time
import resource

import numpy as np
import torch as th
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc, ndtr, ndtri

from archive import load
from spec import A, BOOT, CACHE, HERE, TEST, TIMES
from az.zoo import initialize, flat

th.set_grad_enabled(False)
th.set_num_threads(1)


def ordinary(seed):
    def mean(k):
        def tail(x):
            return betainc(11-k,k,ndtr(-x))-betainc(k,11-k,ndtr(-x))
        return quad(tail,0,12,epsabs=1e-13)[0]
    values = th.tensor([mean(i) for i in range(1,11)],dtype=th.float64)
    assert (values.diff()>0).all() and values.sum().abs()<1e-10
    x = th.from_numpy(np.random.default_rng(seed).standard_normal((32768,10)))
    reflected = x-x.sum(1,True)/5
    rank = (x[:,:,None]>x[:,None,:]).sum(2)
    ordered = values[rank]
    y = (rank==8).long().argmax(1)
    cx = th.from_numpy(np.random.default_rng(seed+3).standard_normal((4096,10)))
    return x,reflected,ordered,y,cx,cx.topk(2,dim=1).indices[:,1]


def corners(seed,k):
    # Rebuild all four sequences, and infer targets from each resulting rank.
    rng = np.random.default_rng(seed)
    n,u = 8192,10-k
    x = rng.standard_normal((n,k))
    a = x.argmax(1)
    rows = np.arange(n)
    rest = x.copy()
    rest[rows,a] = -np.inf
    b = rest.argmax(1)
    rev = x.copy()
    rev[rows,a],rev[rows,b] = x[rows,b],x[rows,a]
    m,s = ndtr(x[rows,a]),ndtr(x[rows,b])
    low = s[:,None]*rng.random((n,u))
    high = m[:,None]*rng.random((n,u))
    spot = rng.integers(0,u,n)
    high[rows,spot] = m+(1-m)*rng.random(n)
    four = np.stack([np.column_stack([prefix,ndtri(suffix)]) for prefix in (x,rev) for suffix in (high,low)])
    t = th.from_numpy(four)
    target = t.topk(2,dim=2).indices[:,:,1]
    np.testing.assert_array_equal(target.numpy(),np.array([a,b,b,a]))
    mass = np.minimum(u*(1-m)*m**(u-1),s**u)
    return t.flatten(0,1),target,th.from_numpy(mass/mass.sum())


def native(net,row):
    th.nn.utils.vector_to_parameters(th.tensor(row,dtype=th.float64),net.parameters())
    def states(x):
        return net[0](x[...,None])[1][0]
    return states,net[1],net[0].weight_ih_l0.flatten()


def ordinary_stats(hidden,linear,panel):
    x,reflection,ordered,y,cx,cy = panel
    logits = linear(hidden(x))
    pred = logits.argmax(1)
    margin = linear(hidden(cx))
    margin -= margin.gather(1,cy[:,None])
    def derivative(t):
        return (th.softmax(margin*t,1)*margin).sum().item()
    t = 1e-6 if derivative(1e-6)>=0 else brentq(derivative,1e-6,1024,xtol=1e-12)
    tuned = logits*t
    assert th.equal(tuned.argmax(1),pred)
    hits = (pred==y).double().mean().item()
    order = (linear(hidden(ordered)).argmax(1)==y).double().mean().item()
    flip = (linear(hidden(reflection)).argmax(1)!=pred).double().mean().item()
    ce = th.nn.functional.cross_entropy
    return dict(acc=hits,order=order,flip=flip,ce=ce(logits,y).item(),tuned=ce(tuned,y).item())


def joint(logits,y,w):
    top = logits.topk(2,dim=2)
    win = (top.indices[:,:,0]==y)&(top.values[:,:,0]>top.values[:,:,1])
    return (win.all(0)*w).sum().item()


def reversal_stats(hidden,linear,panel,k,wi=None):
    seq,y,w = panel
    h = hidden(seq).view(4,-1,16)
    z = linear(h)
    margin = z.gather(2,y[...,None])-z.gather(2,y[[1,0,3,2],:,None])
    # Opponent is the runner-up target from toggling H/L, holding prefix fixed.
    margin = margin[:,:,0]
    stats = {'R'+k:joint(z,y,w),'pair'+k:((margin>0).all(0)*w).sum().item(),
             'share'+k:((margin@w).sum()/(abs(margin)@w).sum()).item()}
    if wi is not None:
        old = linear.weight[:9]
        unit = ((old-old.mean(0)).square().sum(0)*wi.square()).argmax().item()
        f = h[:,:,unit].reshape(2,2,-1)
        additive = f.mean(0,True)+f.mean(1,True)-f.mean((0,1),True)
        remove = (f-additive).reshape(4,-1)
        orientation = remove[[0,0,2,2]]
        th.testing.assert_close(remove.abs(),orientation.abs())
        def edit(v):
            g = h.clone()
            g[:,:,unit] -= v
            return joint(linear(g),y,w)
        cut,sham = edit(remove),.5*(edit(orientation)+edit(-orientation))
        stats.update(id=unit,cut=cut,sham=sham,extra=sham-cut)
    return stats


def control_check(net,weights,scores,arms,fields,n,panel):
    x,y = panel[0],panel[3]
    worst = np.zeros(3)
    checks = 0
    for arm in arms:
        if arm in ('N','K'):
            continue
        t = 6144 if arm.startswith('N') else {'P':8192,'U':65536}.get(arm,4096)
        size = 8192 if t==6144 else 32768
        j = TIMES.searchsorted(t)
        for i,row in enumerate(weights[arm][:n,j]):
            states,output,_ = native(net,row)
            z = output(states(x[:size]))
            value,label = z.max(1)
            hits = (label==y[:size]).double().mean().item()
            ties = ((z==value[:,None]).sum(1)>1).double().mean().item()
            ce = th.nn.functional.cross_entropy(z,y[:size]).item()
            ref = scores[0,i,arms.index(arm),j,[fields.index(f) for f in ('acc','tie','ce')]]
            err = np.abs(ref-[hits,ties,ce])
            assert err[0]==err[1]==0 and err[2]<1e-9*(1+abs(ce)),(i,arm,t,ref,err)
            worst = np.maximum(worst,err)
            checks += 1
    print('Independent native control checkpoints',checks,'max error acc tie CE',worst)


def floor_check(net,weights,x,y):
    """Held-out FP32 rows where the logit norm floor weakens the C/D intervention."""
    x = x.float()
    one = th.nn.functional.one_hot(y,10).float()
    for arm in 'CD':
        for t in (4096,8192):
            hits = []
            for row in weights[arm][:,TIMES.searchsorted(t)]:
                th.nn.utils.vector_to_parameters(th.tensor(row),net.parameters())
                p = net[1](net[0](x[...,None])[1][0]).softmax(1)
                v = p-.1-A*(one-.1) if arm=='C' else A*(p-one)
                hits.append((v.norm(dim=1)<1e-12).float().mean().item())
            print('Held-out FP32 floor at 1e-12, 4096 calibration rows 828113',arm,t,'mean',np.mean(hits),'max',np.max(hits))


def audit(path,ncheck):
    weights,raw,s = load(path)
    n = len(s['seeds'])
    assert ncheck<=n
    for i,seed in enumerate(s['seeds']):
        np.testing.assert_array_equal(flat(initialize(int(seed))),weights['N'][i,0])
    print('Regenerated CPU initializations exactly',n)
    scores,arms,fields = s['scores'],list(s['arms']),list(s['fields'])
    for j,(field,threshold) in enumerate([('acc',.03),('order',.03),('R7',.01)]):
        main = scores[0,:,:,TIMES.searchsorted(4096),fields.index(field)]
        x = main[:,arms.index('K')]-main[:,arms.index('N')]
        idx = np.random.default_rng(BOOT).integers(n,size=(20000,n))
        lo,hi = np.quantile(x[idx].mean(1),[.025,.975])
        print('Independent direct bootstrap',field,x.mean(),lo,hi,'lower clears',lo>threshold)
    net = initialize(0).double()
    start = time.monotonic()
    errors = {}
    comparisons = 0
    for repeat in [0,1]:
        seed = TEST+10*repeat
        profiles = ordinary(seed)
        q7,q9 = corners(seed+1,7),corners(seed+2,9)
        if repeat==0:
            control_check(net,weights,scores,arms,fields,ncheck,profiles)
        for i in range(ncheck):
            for arm in 'NK':
                for step in [4096,8192]:
                    j = TIMES.searchsorted(step)
                    hidden,linear,wi = native(net,weights[arm][i,j])
                    obs = reversal_stats(hidden,linear,q9,'9',wi if step==8192 else None)
                    if step==4096:
                        obs.update(ordinary_stats(hidden,linear,profiles))
                        obs.update(reversal_stats(hidden,linear,q7,'7'))
                    for field,value in obs.items():
                        ref = scores[repeat,i,arms.index(arm),j,fields.index(field)]
                        err = abs(value-ref)
                        errors[field] = max(errors.get(field,0),float(err))
                        assert err < 1e-9,(i,arm,step,field,value,ref)
                        comparisons += 1
            if (i+1)%16==0:
                print('panel',seed,'verified',i+1,'paired starts')
    if ncheck==n:
        x,y = profiles[-2:]
        floor_check(net.float(),weights,x,y)
    print('Independent full-sequence CPU count',comparisons,'max errors',errors)
    print(f'Audit wall {time.monotonic()-start:.2f}s CPU {time.process_time():.2f}s RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}MiB')


if __name__=='__main__':
    path = CACHE if 'cache' in sys.argv else HERE
    n = len(np.load(path/'scores.npz')['seeds'])
    audit(path,n if 'full' in sys.argv else min(n,4))
