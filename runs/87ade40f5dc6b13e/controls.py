"""Archive layer and effective-rate controls on the same panels as the main study."""
import re
import resource
import sys
import time

import numpy as np
import torch as th

from spec import A, CACHE, HERE, TEST, TIMES, digest


def gpu(name,trainer,pilot):
    start = time.monotonic()
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.8,6*2**30/th.cuda.get_device_properties(0).total_memory))
    tr = trainer()
    if sys.argv[1]=='pilot':
        pilot(tr)
    else:
        assert sys.argv[1]=='train'
        first,n,*args = map(int,sys.argv[2:])
        for seed in range(first,first+n):
            t = time.monotonic()
            w,peak = tr.train(seed,*args)
            np.savez(CACHE/f'{name}{seed}.npz',w=w,peak=peak)
            print(f'{name} seed={seed} digest={digest([w,peak])} paired to main wall={time.monotonic()-t:.3f}s')
    th.cuda.synchronize()
    mem = th.cuda.max_memory_reserved()/2**20
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(f'{name} wall {time.monotonic()-start:.2f}s CPU {time.process_time():.2f}s RSS={rss:.1f}MiB cuda={mem:.1f}MiB')
    assert rss<4096 and mem<8192


def pack(name,arms,first,n,steps=(1024,2048,4096,8192)):
    from score import FIELDS,panels,summarize
    from az.field import unpack
    from experiments.reversal import advance
    from scipy.special import logsumexp
    panel = panels(TEST)
    x = panel[1]
    start = time.monotonic()
    weights,peaks = [],[]
    log = '\n'.join(f.read_text() for f in CACHE.glob(name+'*.log'))
    hashes = dict(re.findall(name+r' seed=(\d+) digest=([a-f0-9]{64})',log))
    for i,seed in enumerate(range(first,first+n)):
        with np.load(CACHE/f'{name}{seed}.npz') as data:
            w,peak = data['w'],data['peak']
        assert digest([w,peak])==hashes[str(seed)]
        if i==0:
            grid = TIMES[:w.shape[1]]
            checks = [step for step in steps if step in grid]
            raw = np.empty((n,len(arms),len(checks),len(FIELDS)+4))
        assert w.shape==(len(arms),len(grid),432)
        for j in range(len(arms)):
            for k,step in enumerate(checks):
                row = w[j,grid.searchsorted(step)]
                model = unpack(row.astype(float),16,10)
                h = advance(model,np.zeros((len(x),16)),x)
                stats = summarize(row,panel,step)
                stats += [np.linalg.norm(model.Wh),np.linalg.norm(model.Wo),np.sqrt((h*h).mean())]
                z = h@model.Wo.T/A
                stats.append((logsumexp(z,1)-z[np.arange(len(z)),panel[2]]).mean())
                raw[i,j,k]=stats
        weights.append(w)
        peaks.append(peak)
        if (i+1)%8==0:
            print(name,'CPU',i+1,'wall',time.monotonic()-start,'CPU',time.process_time())
    np.savez_compressed(HERE/f'{name}.npz',weights=np.stack(weights),peaks=np.stack(peaks),results=raw,
                        seeds=np.arange(first,first+n),arms=list(arms),times=grid,checks=checks,
                        fields=FIELDS+['Wh','Wo','hRMS','effCEcal'])
    print(f'{name} verified hashes wall={time.monotonic()-start:.2f}s CPU={time.process_time():.2f}s')
