"""Private arithmetic intervention on dR only, with no change to any published trainer."""
from functools import cache
from time import monotonic

from base import BASE, HERE, grouped, np, th, train
from panel import CACHE, save
from variants import Cudnn
from rounding import describe


@cache
def rounded():
    src = (HERE/'.cache'/'grad.cu').read_text()
    old = 'g[k] += u*unit(h[t-1],k);'
    new = 'g[k] += round10(u)*round10(unit(h[t-1],k));'
    assert src.count(old)==1
    q = '''
    __device__ __forceinline__ float round10(float x) {
        unsigned v = __float_as_uint(x);
        return __uint_as_float((v + 4095u + ((v >> 13) & 1u)) & 0xffffe000u);
    }
    '''
    return th.cuda._compile_kernel(q+src.replace(old,new),'backward')


def chain(seeds):
    orig = train.backward
    try:
        train.backward = rounded
        return grouped(seeds)
    finally:
        train.backward = orig


def invert_local(z):
    seeds = z['local_seeds']
    g = chain(seeds)
    raw = z['local_raw'].reshape(-1,len(seeds),14,432)
    rows = []
    for t,a in zip(z['ages'],raw):
        g.start(a[:,:3],int(t))
        g.advance(1)
        q = g.w.grad.cpu().numpy()
        # Only the recurrent gradient may change.
        assert np.array_equal(q[:,:16],a[:,4,:16]) and np.array_equal(q[:,272:],a[:,4,272:])
        out = g.state()
        rows.append(np.stack([q,out[:,2]],axis=1))
    return np.stack(rows)


def through_warmup(seeds,sg):
    """C,G have the same optimizer. C0 disables cuDNN TF32 and G10 rounds dR factors."""
    ages = np.array([1,64,256,1024,4096,BASE])
    tic = monotonic()
    g = chain(seeds)
    group = []
    for t in ages:
        g.advance(int(t)-g.age)
        group.append(g.state())
    g10 = np.stack(group)
    stocks = []
    for tf in (True,False):
        with th.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=tf):
            c = Cudnn(seeds[0])
            rows = []
            for seed in seeds:
                c.reset(seed,sg[seed][0][0,0])
                branch = []
                for t in ages:
                    c.run(int(t)-int(c.t.item()))
                    assert c.t.item()==t and th.equal(c.x,train.stock_x(seed,t-1))
                    branch.append(c.read())
                rows.append(branch)
            print('C TF32',tf,'through warmup elapsed',round(monotonic()-tic,2))
            stocks.append(np.stack(rows,axis=1))
    native,strict = stocks
    with np.load(CACHE/'variants.npz') as a:
        assert np.array_equal(native[-1],a['c'])
    ref = np.array([[sg[s][t][1] for s in seeds] for t in ages])
    save(CACHE/'inversion.npz',precision_ages=ages,c_history=native,c0=strict,g10=g10)
    describe(ages,native,strict,ref,g10)
