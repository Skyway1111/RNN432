"""Post hoc. Match the number or cumulative learning rate of natural updates."""
import sys
import time
from hashlib import sha256

import numpy as np

from spec import BOOT, CACHE, FIRST, HERE, SPLIT, STOP, SWITCH, TEST, TIMES
from train import RATES


def report():
    with np.load(HERE/'scores.npz') as z:
        scores = z['scores'][0]
        columns = z['fields'].tolist()
        seeds = z['seeds']
    series = scores[:,1,np.searchsorted(TIMES,np.arange(4096,SWITCH+1,4096)),0]
    crossed = ((series[:,1:]>=.10)&(series[:,:-1]>=.10)).any(1)
    print('Seed diagnostics. T crossings and trajectories at 4096-step intervals')
    for seed,curve in zip(seeds[crossed],series[crossed]):
        print(seed,*np.round(curve,6))
    print('All T at t0, largest R10', series[:,-1].max())
    r = scores[:,1,-1,0]
    print('T after 65536 natural updates with R10 below .10', *seeds[r<.10])
    print('End R10 min p10 p25 p50 p75 p90 max')
    for name,v in zip('NTC',scores[:,:3,-1,0].T):
        print(name,*np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),6))
    rate = np.r_[0.,np.cumsum(RATES,dtype=float)]
    grid = TIMES[:SPLIT+1]
    draws = np.random.default_rng(BOOT).integers(len(scores),size=(20000,len(scores)))
    print('Post hoc recovery. T after resuming natural labels minus N on the same seeds, paired 95% intervals.')
    print('N after equal total steps, after equal natural steps, or interpolated linearly in cumulative LR at saved checkpoints.')
    print('Only natural-label updates enter LR matching. Batches, Adam histories and rate sequences differ from early N.')
    print('The schedule is unchanged. R10 and H are probabilities. G normalized, Ii and I raw.')
    for k in (4096,8192,16384,32768,65536):
        post = np.searchsorted(TIMES, SWITCH+k)
        pre = np.searchsorted(TIMES, k)
        target = rate[SWITCH+k]-rate[SWITCH]
        hi = np.searchsorted(rate[grid],target)
        lo = hi-1
        alpha = (target-rate[grid[lo]])/(rate[grid[hi]]-rate[grid[lo]])
        equivalent = np.interp(target,rate,np.arange(len(rate)))
        print(f'+{k} N early LRsum={rate[k]:.6f} T natural LRsum={target:.6f} N equivalent step={equivalent:.1f}')
        for metric in ['R10','H','L','G','Ii','I']:
            v = scores[:,:,:,columns.index(metric)]
            n = v[:,0]
            control = (1-alpha)*n[:,lo]+alpha*n[:,hi]
            diff = v[:,1,post,None] - np.stack([n[:,post],n[:,pre],control],axis=1)
            m = diff.mean(0)
            bounds = np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
            print(f'{metric:3}',*(f'{a: .6f}[{l: .6f},{h: .6f}]' for a,(l,h) in zip(m,bounds.T)))


END = 187104


def extension_rates():
    t = np.arange(STOP,END)
    tail = (.01*np.maximum(.01**(2*t/2**20),.01)).astype('f')
    rates = np.r_[RATES,tail]
    target = rates[:SWITCH].sum(dtype=float)
    dose = rates[SWITCH:].sum(dtype=float)
    assert dose-rates[-1] < target <= dose
    print(f'First ARC step {END} with resumed LR sum >= {target:.8f}. Actual {dose:.8f}.')
    return rates


def extend(first, count):
    import train
    from crossover import origins
    train.RATES = extension_rates()  # additional rates for this process only
    train.setup()
    trainer = train.Trainer()
    train.fork_check(trainer)
    for seed in range(first,first+count):
        start = time.monotonic()
        base = np.load(CACHE / f'{seed}.npy')
        trainer.restore(origins(trainer,seed,base)[1])
        w,_ = trainer.run(None,np.r_[TIMES[SPLIT:],END])
        w = w.cpu().numpy()
        np.testing.assert_array_equal(w[:-1],base[1,SPLIT+1:])
        assert np.isfinite(w).all()
        np.save(CACHE/f'long{seed}.npy',w[-1])
        print(f'{seed} exact through {STOP}, {END} sha256={sha256(w[-1].tobytes()).hexdigest()} {time.monotonic()-start:.3f}s')
    train.cost()


def endpoint():
    from measure import CORE, panel, summarize, unpack
    extension_rates()
    rows = np.load(HERE/'extended.npy')
    n = len(rows)
    with np.load(HERE/'weights.npz') as z:
        data = np.stack([z['pre'][:n,0,-1],z['post'][:n,1,-1],rows],axis=1)
    print(f'Exploratory only. First {n} seeds {FIRST}..{FIRST+n-1}, time-limited. PCG64 {TEST}, same 65536 quartets.')
    print(f'Columns N at {SWITCH}, resumed T at {STOP}, resumed T at {END}. Bootstrap intervals on paired differences.')
    sample = panel(TEST,65536)
    values = np.array([[summarize(unpack(w),sample) for w in triple] for triple in data])
    draws = np.random.default_rng(BOOT).integers(n,size=(20000,n))
    from audit import quartets, recount
    pack = quartets(TEST,65536)
    for w,stats in zip(rows,values[:,2]):
        ref = recount(w,pack,True)[[0,2,3,6]]
        np.testing.assert_allclose(ref,stats[[CORE.index(k) for k in ('R10','H','L','G')]],atol=2e-12)
    print('Independent CPU extension recount passed for all R10, H, L and G')
    for k in ['R10','H','L','G']:
        v = values[:,:,CORE.index(k)]
        diff = v[:,2,None]-v[:,[1,0]]
        bounds = np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
        print(k,*np.round(v.mean(0),6),'extended - resumed, extended - N',
              *(f'{m:.6f}[{lo:.6f},{hi:.6f}]' for m,(lo,hi) in zip(diff.mean(0),bounds.T)))
    for seed,v in enumerate(values[:,:,0],FIRST):
        print('R10',seed,*np.round(v,6))


if __name__ == '__main__':
    if sys.argv[1:2] == ['extend']:
        extend(*map(int,sys.argv[2:]))
    elif sys.argv[1:2] == ['pack']:
        rows = [np.load(CACHE/f'long{FIRST+j}.npy') for j in range(int(sys.argv[2]))]
        np.save(HERE/'extended.npy',np.stack(rows))
        endpoint()
    elif sys.argv[1:2] == ['check']:
        extension_rates()
    else:
        report()
        if (HERE/'extended.npy').exists():
            endpoint()
