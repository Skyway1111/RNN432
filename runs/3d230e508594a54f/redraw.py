"""Near-label redraws with equal raw gradient covariance."""
import ctypes as ct
from functools import cache

import numpy as np

from az.native import F64, I32, INT, kernel
from common import HERE, B, CUT, WARM, END, BLOCK, tiny, rng, rates, take, cohort, blocks, save

WIDTH = np.pi/64
POLICIES = ['Coin','Event','Zero','Full','Quarter','Cluster']
MODES = POLICIES + ['mCoin','mEvent','vCoin','vEvent','Native']
TIMES = CUT+np.array([1,2,4,8,16,32,64,128,256,512,1024,2048,4096,6144,
                      8192,9216,10240,12288,16384,20480,24576])


@cache
def library():
    tiny._kernel()
    marked = kernel(HERE/'wedge.cpp','marked',
                    (ct.c_void_p,INT,INT,INT,INT,I32,F64,I32,I32,F64,INT,F64,F64),
                    '-march=native','-ffast-math','-fopenmp-simd')
    extract = kernel(HERE/'wedge.cpp','extract',(INT,INT,F64,I32,I32),
                     '-march=native','-ffast-math','-fopenmp-simd')
    extract.restype = INT
    return extract,marked


def parameters(names):
    def code(name):
        if name=='Native':
            return [0,0]
        base = name[1:] if name[0] in 'mv' else name
        return [1<<POLICIES.index(base), {'m':1,'v':2}.get(name[0],3)]
    assert len(names)<=16
    return np.array([code(a) for a in names],np.int32)


def conditional(p, gen, n):
    r = p*gen.rayleigh(size=n)
    theta = gen.uniform(np.pi/4-WIDTH,np.pi/4+WIDTH,size=n)
    return np.stack([r*np.cos(theta),r*np.sin(theta)])


def masks(counts, gen):
    n = len(counts)
    coin = gen.integers(2,size=n)
    number = gen.integers(3,size=n)
    # Rank within each wedge-count stratum by randomly ordered 256-update blocks.
    rank = gen.permutation((n+255)//256)
    rank = rank[np.arange(n)//256]+gen.random(n)
    cluster = np.zeros(n,int)
    for c in np.unique(counts):
        idx = np.flatnonzero(counts==c)
        cluster[idx[np.argsort(rank[idx])[:coin[idx].sum()]]] = 1
    assert np.array_equal(np.bincount(counts[coin>0]),np.bincount(counts[cluster>0]))
    rate = np.stack([coin,np.full(n,.5),np.where(number==0,0.,.75),
                     np.where(number==2,1.,.25),.25+.5*coin,cluster])
    u = gen.random(counts.sum())
    mask = u<np.repeat(rate,counts,axis=1)
    bits = (1<<np.arange(len(rate),dtype=np.int32))@mask.astype(np.int32)
    dose = np.stack([rate.mean(1),(rate**2).mean(1),mask.mean(1),
                     (rate[:,1:]!=rate[:,:-1]).mean(1)],1)
    return bits, dose


def batches(seed,p,alt,n=WARM-CUT):
    extract,_ = library()
    x = rng(seed,1+alt*10).standard_normal((n,2,B))
    idx = np.empty(n*B,np.int32)
    cuts = np.empty(n+1,np.int32)
    size = extract(n,p,x,cuts,idx)
    near = idx[:size]
    pair = np.vstack([x.ravel()[near],x.ravel()[near+B],conditional(p,rng(seed,2+alt*10),size)])
    bits,dose = masks(np.diff(cuts),rng(seed,3+alt*10))
    return x, cuts, bits, pair, dose


def history(a, d, c, grid):
    # Count excursions and first/last changes even if they happen between evaluation dates.
    entered = (a[1:]<0)&(a[:-1]>=0)
    back = (a[1:]>=0)&(a[:-1]<0)
    germ = (a[1:]<0)&(d[1:]>0)
    first = np.where(entered.any(0),entered.argmax(0)+1,0)
    arm = np.arange(a.shape[1])
    at = np.stack([a[first,arm],d[first,arm],c[first,arm]],1)
    out = []
    for length in grid:
        def when(m):
            return np.where(m[:length].any(0),m[:length].argmax(0)+1,length+1)
        out.append(np.stack([when(entered),when(back),when(germ),entered[:length].sum(0),
                             back[:length].sum(0),germ[:length].sum(0),
                             np.sum(a[1:length+1]<0,axis=0)],1).astype(np.int32))
    return np.stack(out),at


def trial(row,names=MODES,alt=0,probe=None):
    train = tiny._kernel()
    _,marked = library()
    seed, k, p = row['seed'],row['k'],row['p']
    x,cuts,bits,pair,dose = batches(seed,p,alt)
    future = rng(seed,4+10*alt)
    arms = len(names)
    cfg = parameters(names)
    state = np.tile(row['state'],(arms,1,1))
    release = np.zeros((arms,2),np.int32)
    out = np.empty((BLOCK,arms,10))
    snaps = np.empty((len(TIMES),arms,10))
    record = np.empty((3,END-CUT+1,arms))
    j = 1-k
    def track(dst,w):
        dst[0] = p*w[...,j]
        dst[1] = p*(w[...,8+j]-w[...,6+j])
        dst[2] = w[...,3+k]
    track(record[:,0],state[:,0])
    for t in range(CUT,END,BLOCK):
        left = t-CUT
        if t<WARM:
            def advance(t0,n,dest):
                marked(train,t0,n,arms,k,cfg,x[t0-CUT:],cuts[t0-CUT:],bits,pair,len(bits),state,dest)
            if probe and (t==CUT or t==WARM-BLOCK):
                previous = state.copy()
                advance(t,1,out)
                probe(t,previous,state,x[left],cuts[left:left+2],bits,pair,cfg)
                advance(t+1,BLOCK-1,out[1:])
            else:
                advance(t,BLOCK,out)
            if t+BLOCK==WARM:
                warm = state.copy()
        else:
            train(t,BLOCK,arms,future.standard_normal((BLOCK,2,B)),state,out,release)
        if t==CUT:
            early = out[:64].copy()
        track(record[:,left+1:left+BLOCK+1],out)
        sel = (TIMES>t)&(TIMES<=t+BLOCK)
        snaps[sel] = out[TIMES[sel]-t-1]
    np.testing.assert_array_equal(state[:,0],snaps[-1])
    assert np.isfinite(record).all() and np.isfinite(state).all()
    trace,first = history(*record,grid=[WARM-CUT,END-CUT])
    return dict(seed=seed, dose=dose, count=len(bits), snaps=snaps, warm=warm,
                history=trace, first=first, early=early[7::8])


def run(n,alt,names):
    meta = cohort(n)
    library()
    tag = f'wedge{alt}'
    rows = [take(meta,i) for i in range(n)]
    raw = blocks(tag,lambda z:trial(z,names,alt),rows)
    np.testing.assert_array_equal(raw['seed'],meta['seed'])
    save(tag,raw)


if __name__ == '__main__':
    import sys
    rep = int(sys.argv[1])
    run(int(sys.argv[2]),rep,MODES if rep==0 else POLICIES[:4])
