"""Independent stock CPU training and native FP64 scoring on new streams."""
from copy import deepcopy
import resource
import sys
import time

import numpy as np
import torch as th

from audit import corners, native, ordinary, ordinary_stats, reversal_stats
from az.zoo import flat, initialize
from spec import A, CACHE, FIRST, HERE, PILOT, RATES, TEST, digest

ARMS = ('N','P','R*')
TIMES = (4096,8192)
SEEDS = np.arange(FIRST+16,FIRST+32)


@th.enable_grad()
def train(seed,times=TIMES):
    init = initialize(seed)
    rng = th.Generator().manual_seed(seed+2000000)
    paths = []
    for arm in ARMS:
        model = deepcopy(init)
        if arm == 'R*':
            groups = [dict(params=model[0].parameters()),
                      dict(params=model[1].parameters(),lr=.01/A,weight_decay=.001*A)]
        else:
            groups = model.parameters()
        opt = th.optim.AdamW(groups,lr=.01,weight_decay=.001)
        lr = th.optim.lr_scheduler.LambdaLR(opt,lambda t:min(t/16384,1)*max(.01**(2*t/2**20),.01))
        paths.append((model,opt,lr))
    snaps = []
    for t in range(times[-1]):
        x = th.randn(1024,10,generator=rng)
        y = x.argsort(1)[:,-2]
        for a,(net,opt,lr) in zip(ARMS,paths):
            opt.zero_grad()
            z = net[1](net[0](x[...,None])[1][0])
            if a=='P' and t<4096:
                label = th.full_like(z,(1-A)*.1)
                label.scatter_(1,y[:,None],A+(1-A)*.1)
                loss = th.nn.functional.cross_entropy(z,label)
                if t==0:
                    direct = th.nn.functional.cross_entropy(z,y,label_smoothing=1-A)
                    th.testing.assert_close(loss,direct)
            else:
                loss = th.nn.functional.cross_entropy(z,y)
            loss.backward()
            if t+1 in times or t==1:
                for group in opt.param_groups:
                    assert np.isclose(group['lr']*group['weight_decay'],.001*RATES[0,t],rtol=1e-12,atol=1e-20)
                    assert group['eps']==1e-8
            opt.step()
            lr.step()
        if t+1 in times:
            snaps.append([flat(net).astype('f') for net,_,_ in paths])
    out = np.asarray(snaps)
    np.testing.assert_equal(np.isfinite(out).all(),True)
    return out


def acquire(first,count,smoke=False):
    start = time.monotonic()
    panel = ordinary(TEST+60)
    q7,q9 = corners(TEST+61,7),corners(TEST+62,9)
    net = initialize(0).double()
    for seed in range(first, first+count):
        weights = train(seed,(64,128) if smoke else TIMES)
        raw = []
        for rows in weights:
            snapshots = []
            for row in rows:
                h,linear,wi = native(net,row)
                obs = ordinary_stats(h,linear,panel)
                obs.update(reversal_stats(h,linear,q7,'7'))
                obs.update(reversal_stats(h,linear,q9,'9',wi))
                snapshots.append(list(obs.values()))
            raw.append(snapshots)
        vals = np.array(raw)
        assert np.isfinite(vals).all()
        if not smoke:
            np.savez(CACHE/f'cpu{seed}.npz',weights=weights,scores=vals,fields=list(obs))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        print(f'CPU replicate {seed} hash={digest([weights,vals])} wall={time.monotonic()-start:.3f}s CPU={time.process_time():.3f}s RSS={rss:.1f}MiB')
        assert rss<1500


def pack():
    import re
    log = '\n'.join(p.read_text() for p in CACHE.glob('cpu*.log'))
    hashes = dict(re.findall(r'CPU replicate (\d+) hash=([a-f0-9]{64})',log))
    w,x = [],[]
    for seed in SEEDS:
        with np.load(CACHE/f'cpu{seed}.npz') as raw:
            w.append(raw['weights'])
            x.append(raw['scores'])
            fields = raw['fields']
        assert digest([w[-1],x[-1]])==hashes[str(seed)]
    np.savez_compressed(HERE/'cpu.npz',seeds=SEEDS,arms=ARMS,times=TIMES,fields=fields,
                        weights=np.stack(w),scores=np.stack(x))


def report():
    from report import Pairs
    data = np.load(HERE/'cpu.npz')
    show = Pairs(len(SEEDS)).show
    print('CPU eager AdamW replication 828016..31 with fresh training and evaluation draws.')
    print('R* physical hard-label readout rate x1/a, same shrink, ordinary epsilon. P is K until 4096, then N.')
    print('time arm',*data['fields'])
    for j,t in enumerate(TIMES):
        v = data['scores'][:,j]
        for a,row in zip(ARMS,v.mean(0)):
            print(t,a,*(f'{e:.7f}' for e in row))
        for key in ['acc','order','flip','ce','tuned','R7','R9','extra']:
            n,k,r = v[:,:,list(data['fields']).index(key)].T
            show(f'P-N {key} {t}',k-n)
            show(f'R*-N {key} {t}',r-n)
            show(f'R*-P {key} {t}',r-k)


if __name__=='__main__':
    assert not th.cuda.is_available() and th.get_num_threads()==1
    if sys.argv[1]=='pilot':
        acquire(PILOT,1,True)
    elif sys.argv[1]=='pack':
        pack()
    elif sys.argv[1]=='report':
        report()
    else:
        acquire(*map(int,sys.argv[1:]))
