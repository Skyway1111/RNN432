"""What part of the R difference transfers with only the signed pair interaction?"""
import time
from typing import NamedTuple
import numpy as np

from experiments.reversal import advance, wins
from measure import panel, unpack
from spec import BOOT, HERE, TEST


class State(NamedTuple):
    slack: np.ndarray
    j: np.ndarray
    ji: np.ndarray
    rms: float
    gate: int
    g: float


def receiver(row):
    w = unpack(row)
    return np.argmax(np.abs(w.Wi)*w.Wo[:-1].std(0))


def state(row, q, mass, i=None):
    w = unpack(row)
    if i is None:
        i = receiver(row)
    h = advance(w, np.zeros((*q.prefix.shape[:2],16)), q.prefix)
    f = np.maximum((h@w.Wh.T)[:,None] + q.suffix[None]*w.Wi,0)
    z = f@w.Wo.T
    e, ok = wins(z, q.target)
    a,b = q.target[0]
    p = np.arange(len(a))
    center = (z[:,:,p,a]+z[:,:,p,b])/2
    z[:,:,p,a] = z[:,:,p,b] = -np.inf
    slack = e - 2*np.maximum(0,z.max(-1)-center)
    assert np.array_equal(slack>0,ok)
    j = e.mean((0,1))
    assert min(j-slack.min((0,1))) >= -1e-12
    r = w.Wo[a,i]-w.Wo[b,i]
    ji = (f[0,0,:,i]-f[0,1,:,i]-f[1,0,:,i]+f[1,1,:,i])*r/4
    bound = np.abs(w.Wi[i]*r)*(q.suffix[0,:,0]-q.suffix[1,:,0])
    g = (mass@ji)*4/(mass@bound) if mass@bound else 0.
    return State(slack,j,ji,np.sqrt(mass@(e*e).mean((0,1))),i,g)


def contrasts(a,b,mass):
    def rate(slack):
        return mass@(slack>0).all((0,1))

    def swap(d):
        # d is a change to J in normalized units, with opposite direction in a and b.
        plus = b.slack/scale_b + d
        minus = a.slack/scale_a - d
        effect = (rate(plus)-rb+ra-rate(minus))/2
        sham = 0.
        for sign in (-1.,1.):
            orientation = sign*d*np.array([1.,-1.])[:,None]
            sham += (rate(b.slack/scale_b+orientation)-rb+ra-rate(a.slack/scale_a-orientation))/4
        return effect,sham,rate(plus)-rb,ra-rate(minus)

    ra,rb = rate(a.slack),rate(b.slack)
    scale_a = scale_b = 1.
    raw = swap(a.j-b.j)[0]
    scale_a,scale_b = a.rms,b.rms
    whole = swap(a.j/scale_a-b.j/scale_b)
    one = swap(a.ji/scale_a-b.ji/scale_b)
    return [ra-rb,raw,*whole,*one[:2],a.g-b.g]


def transfer():
    start = time.monotonic()
    with np.load(HERE/'scores.npz') as z:
        seeds = z['seeds']
        if 'cross' in z:
            extra = list(map(tuple,z['extra_arms']))
            step = z['steps'][-1]
        else:
            extra = []
    with np.load(HERE/'weights.npz') as z:
        pre = z['pre'][:,:,-1]
        if extra:
            post = z['post'][:,:,{8192:2,16384:3}[step]]
            added = z['extra']
    q,mass,_ = panel(TEST+6,16384)
    out = []
    for n,ws in enumerate(pre):
        nat,t,c = [state(w,q,mass) for w in ws]
        row = [contrasts(nat,t,mass), contrasts(c,t,mass)]
        if extra:
            for a in range(3):
                i = receiver(ws[a])
                dest_c = added[n,extra.index((a,2))]
                dest_t = post[n,3] if a==1 else added[n,extra.index((a,1))]
                row.append(contrasts(state(dest_c,q,mass,i),state(dest_t,q,mass,i),mass))
        out.append(row)
    idx = np.random.default_rng(BOOT).integers(len(seeds),size=(20000,len(seeds)))
    weights = np.bincount((idx+len(seeds)*np.arange(len(idx))[:,None]).ravel(),minlength=idx.size)
    weights = weights.reshape(-1,len(seeds))/len(seeds)
    print(f'Exploratory logit transfer, PCG64 {TEST+6} 16384 quartets. 95% paired seed intervals.')
    print('For each corner e=correct-other old logit, J=mean4 e. Strict win iff e > max(0,2 best_nonpair-za-zb).')
    print('Swap only J, offsetting za,zb equally and oppositely. Normalize per model by RMS(e) under min(H,L).')
    print('Effect = mean gain b given a and loss a given b. Sham replaces interaction signs with +/- orientation signs.')
    print('Ji is selected receiver contribution to J, using each endpoint at t0 and a single common pre-crossover index otherwise.')
    print('Logit-space patches need not be on-manifold. Raw column uses no scale correction.')
    comparisons = ['t0 N-T','t0 C-T']
    if extra:
        comparisons += [f'{arm} start +{step} C-T' for arm in 'NTC']
    for name, rows in zip(comparisons,np.swapaxes(out,0,1),strict=True):
        print(name)
        data = np.c_[rows,rows[:,2]-rows[:,3],rows[:,6]-rows[:,7],rows[:,0]-rows[:,2]]
        keys = 'Rdiff Jraw J Jsham gainB lossA Ji Jisham Gdiff J-sham Ji-sham Rdiff-J'.split()
        for key,m,(lo,hi) in zip(keys,data.mean(0),np.quantile(weights@data,[.025,.975],axis=0).T,strict=True):
            print(f' {key:9} {m: .6f} [{lo: .6f},{hi: .6f}]')
    print(f'wall={time.monotonic()-start:.3f}s')


if __name__ == '__main__':
    transfer()
