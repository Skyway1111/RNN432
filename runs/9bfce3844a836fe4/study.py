"""Paired autonomous interventions on the two-step ARC model."""
import argparse
import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import torch

from az import tiny
from az.native import F64, I32, INT
from experiments.tiny_feedback import design

HERE = Path(__file__).resolve().parent
TMP = HERE/'.cache'
CUT, END, LAST = 8192, 16384, 32768
B, CHUNK = 1024, 512
NAMES = 'N R V S KA KC T KB KO KR All I IA IC IAC Hi Lo Coin Early Late Block M3 M2 A C'.split()
SWAPS = 'S_AC N_AC S_K N_K S_raw N_raw S_mom N_mom S_O N_O'.split()
TIMES = np.array([8256,8448,8704,9216,10240,11264,12288,14336,16384])
AFTER = np.array([17408,18432,20480,24576,28672,32768])
ALT = 'N R V S T I IA IC IAC Hi Lo M3 M2'.split()
CONTROLS = 'N S T Hi Lo'.split()
FLAGS = '-std=c++17 -O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared'.split()
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def digest(*arrays):
    h = hashlib.sha256()
    for v in arrays:
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def select(data, ix):
    return {k: v[ix] for k, v in data.items()}


def save(path, z, tick):
    np.savez(path, **z)
    print(path.name, len(z['seed']), digest(*z.values()), f'CPU {time.process_time()-tick:.2f}', flush=True)


def merge(paths):
    rows = [dict(np.load(p)) for p in paths]
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


@cache
def build():
    train = tiny._kernel()
    with tempfile.TemporaryDirectory() as d:
        file = Path(d)/'cov.so'
        subprocess.run(['g++', *FLAGS, HERE/'cov.cpp', '-o', file], check=True)
        lib = ct.CDLL(str(file))
    lib.extract.argtypes = [F64, INT, INT, I32, F64]
    lib.extract.restype = INT
    lib.run.argtypes = [ct.c_void_p, INT, INT, INT, INT, I32, F64, I32, F64, I32, F64, F64, F64]
    lib.run.restype = None
    return train, lib


def support(w):
    """The continuous piecewise linear readout on x=±1 reaches both signs at tails or knots."""
    q = [v.as_integer_ratio() for v in w]
    den = max(d for n, d in q)
    a,b,r,s,t,u,g,h,i,j = [n*(den//d) for n, d in q]
    def score(x, y):
        return (i-g)*max(0, x)+(j-h)*max(0, y)
    signs = [score(a,b), score(-a,-b)]
    for p in (-1,1):
        x,y = max(0,p*a), max(0,p*b)
        m,n = r*x+s*y, t*x+u*y
        signs.append(score(m,n))
        if a:
            signs.append(score(0, (n*a-m*b)*(1 if a>0 else -1)))
        if b:
            signs.append(score((m*b-n*a)*(1 if b>0 else -1), 0))
    return int(min(signs)<0)-int(max(signs)>0) if any(signs) else 2


def sides(w):
    return np.fromiter(map(support,w.reshape(-1,10)), np.int8).reshape(w.shape[:-1])


def rng(seed, stage):
    return np.random.default_rng([int(seed), stage])


def prefix(seed, start, data=None):
    train = tiny._kernel()
    data = rng(seed,0) if data is None else data
    release = np.array([[1536,1536],[0,0]], np.int32)
    duo = np.zeros((2,3,10))
    duo[:,0] = start
    out = np.empty((CHUNK,2,10))
    for t in range(0,CUT,CHUNK):
        train(t,CHUNK,2,data.standard_normal((CHUNK,2,B)),duo,out,release)
    assert np.isfinite(duo).all()
    np.testing.assert_array_equal(duo[:,0],out[-1])
    return duo


def forecast(state):
    w,m,v = state
    k = int(np.argmax(abs(w[:2])))
    j = 1-k
    p = int(np.sign(w[k]))
    A, B0, C = p*w[j], p*w[k], w[3+k]
    y = support(w)
    group = -1 if y==2 else 3 if y==0 else 1 if abs(A)<=.06 else 2 if abs(A)>=.55 else 0
    factor = np.sqrt(v[2+3*k]/np.maximum(v[[j,3+k]],1e-50))
    lam = np.array([C,A])/max(B0,1e-25)*factor
    Z = w[2+3*j]-2*abs(A)-.10
    return dict(k=k, p=p, side=y, group=group, lam=lam, Z=Z, near=abs(Z+.30)<.60, warm=Z>0)


def screen(count):
    """Scan only complete forecast-disagreement blocks, with no suffix outcomes."""
    TMP.mkdir(exist_ok=True)
    t0 = time.process_time()
    seed = np.arange(1740000,1760000)
    start = np.stack([tiny.initial(int(s)) for s in seed])
    signs = design(start)[0]
    flag = signs[:,0]!=signs[:,1]
    idx = np.flatnonzero(flag)
    save(TMP/'initial.npz',dict(seed=seed,start=start,signs=signs),t0)
    print('flagged',flag.sum(),flush=True)
    tiny._kernel()
    def trial(i):
        duo = prefix(seed[i],start[i])
        return dict(seed=seed[i],start=start[i],signs=signs[i],duo=duo,**forecast(duo[0]))
    sizes = np.zeros(5,int)
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,len(idx),64):
            t0 = time.process_time()
            file = TMP/f'screen-{i:04}.npz'
            if not file.exists():
                block = stack(list(pool.map(trial,idx[i:i+64])))
                save(file,block,t0)
            else:
                block = dict(np.load(file))
                np.testing.assert_array_equal(block['seed'],seed[idx[i:i+64]])
            sizes += np.bincount(block['group']+1,minlength=5)
            print('tie,sensitive,lower,upper,bilateral',sizes,flush=True)
            if sizes[1]>=count:
                break


def panel():
    z = merge(sorted(TMP.glob('screen-*.npz')))
    init = dict(np.load(TMP/'initial.npz'))
    ix = np.flatnonzero(init['signs'][:,0]!=init['signs'][:,1])[:len(z['seed'])]
    for key in ('seed','start','signs'):
        np.testing.assert_array_equal(z[key],init[key][ix])
    return z


def cohort(z, kind):
    ix = np.flatnonzero(z['group']==dict(low=1,high=2,bilateral=3).get(kind,0))
    picked = select(z,ix)
    if kind=='ordinary':
        picked.update(stack([forecast(s) for s in picked['duo'][:,1]]))
    return picked


def choices(seed, alt):
    r = rng(seed,3+10*alt)
    steps = END-CUT
    block = r.permutation(np.repeat([0,1],steps//512)).repeat(256)
    return np.column_stack([r.integers(2,size=steps),block,r.integers(2,size=steps),
                            r.integers(6,size=steps),r.integers(3,size=steps)]).astype(np.int32)


def draws(lib, x, p, aux):
    steps = len(x)
    near = np.empty((2,steps*B))
    cuts = np.empty(steps+1, np.int32)
    n = lib.extract(x,steps,p,cuts,near)
    pool = np.empty((4,2,n))
    pool[0] = near[:,:n]
    u,v = aux.random((2,3,n))
    radius = p*np.sqrt(-2*np.log1p(-u))
    angle = np.pi/4+(2*v-1)*(np.pi/64)
    pool[1:,0] = radius*np.cos(angle)
    pool[1:,1] = radius*np.sin(angle)
    return cuts,pool


def warm(seed, state, arms, alt=False, data=None, probe=None):
    train, lib = build()
    meta = forecast(state)
    k,p = meta['k'],meta['p']
    data = rng(seed,1+10*alt) if data is None else data
    aux = rng(seed,2+10*alt)
    coins = choices(seed,alt)
    modes = np.array([NAMES.index(name) for name in arms],np.int32)
    n = len(modes)
    assert len(set(modes))==n and p!=0
    work = np.tile(state,(n,1,1))
    out = np.empty((CHUNK,n,3,10))
    audit = np.zeros((n,4))
    snaps = np.empty((len(TIMES),n,10))
    for t in range(CUT,END,CHUNK):
        x = data.standard_normal((CHUNK,2,B))
        cuts,pool = draws(lib,x,p,aux)
        z = coins[t-CUT:t-CUT+CHUNK]
        lib.run(train,t,CHUNK,n,k,modes,x,cuts,pool,z,work,out,audit)
        if probe is not None:
            probe(t,work,out,x,cuts,pool,z,audit)
        if t==CUT:
            # Gradient autocorrelation before much state divergence, by site.
            sites = [2+3*k,1-k,3+k]
            moments = np.concatenate([work[None],out[:64]])[:,:,1,sites]
            g = 10*(moments[1:]-.9*moments[:-1])
            gram = np.einsum('tai,taj->aij',g,g)
            lag = np.einsum('tai,ta->ai',g[:-1],g[1:,:,0])
        select_t = (TIMES>t)&(TIMES<=t+CHUNK)
        snaps[select_t] = out[TIMES[select_t]-t-1,:,0]
        work[:] = out[-1]
    np.testing.assert_array_equal(snaps[-1],work[:,0])
    for x in (snaps,gram,lag,audit,work):
        if not np.isfinite(x).all():
            raise ValueError((seed,'nonfinite warm'))
    return dict(warm=work,snaps=snaps,gram=gram,lag=lag,audit=audit)


def exchange(src, k):
    """Move A and C reciprocally and restore the dominant preactivation on its active half-plane."""
    j,c,K = 1-k,3+k,2+3*k
    out = []
    for role in ('AC','K','raw','mom','O'):
        for a,b in ((1,0),(0,1)):
            w,m,v = src[a].copy()
            donor = src[b]
            old = w[c]*max(0.,w[j]/w[k])
            new = donor[0,c]*max(0.,donor[0,j]/w[k])
            if role in ('AC','K'):
                w[K] += old-new
            if role in ('AC','raw'):
                w[[j,c]] = donor[0,[j,c]]
            if role=='mom':
                m[[j,c]] = donor[1,[j,c]]
                v[[j,c]] = donor[2,[j,c]]
            if role=='O':
                w[6:] = donor[0,6:]
            out.append(np.stack([w,m,v]))
    return np.stack(out)


def restore(seed, work, alt=False, until=LAST):
    data = rng(seed,4+10*alt)
    train = tiny._kernel()
    state = work.copy()
    n = len(work)
    release = np.zeros((n,2), np.int32)
    out = np.empty((CHUNK,n,10))
    snaps = []
    for t in range(END,until,CHUNK):
        train(t,CHUNK,n,data.standard_normal((CHUNK,2,B)),state,out,release)
        if t+CHUNK in AFTER:
            snaps.append(out[-1].copy())
    np.testing.assert_array_equal(out[-1],state[:,0])
    if not np.isfinite(state).all():
        raise ValueError((seed,'nonfinite restoration'))
    return np.stack(snaps)


def trial(seed, state, arms, alt=False, swap=False):
    z = warm(seed,state,arms,alt)
    work = z['warm']
    if swap:
        add = exchange(work[[arms.index('N'),arms.index('S')]],forecast(state)['k'])
        work = np.concatenate([work,add])
    return dict(seed=seed,**z,late=restore(seed,work,alt))


def run(kind, left, right):
    build()
    arms = NAMES if kind=='main' else ALT if kind=='alt' else CONTROLS
    z = cohort(panel(),kind)
    assert 0<=left<right<=len(z['seed'])
    def one(i):
        return trial(z['seed'][i],z['duo'][i,int(kind=='ordinary')],arms,kind=='alt',kind=='main')
    with ThreadPoolExecutor(2) as pool:
        for i in range(left,right,8):
            path = TMP/f'{kind}-{i:04}.npz'
            if path.exists():
                continue
            start = time.process_time()
            save(path,stack(list(pool.map(one,range(i,min(i+8,right))))),start)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind',choices=['screen','panel','main','alt','ordinary','low','high','bilateral'])
    parser.add_argument('right',nargs='?',type=int,default=384)
    parser.add_argument('--left',type=int,default=0)
    a = parser.parse_args()
    if a.kind=='screen':
        screen(a.right)
    elif a.kind=='panel':
        z=panel()
        print('G',len(z['seed']),'range',z['seed'][[0,-1]],'counts',np.bincount(z['group']+1))
        pick = select(cohort(z,'main'),slice(a.right))
        print('ordered',len(pick['seed']),pick['seed'][[0,-1]],'warm,near',pick['warm'].sum(),
              pick['near'].sum(),digest(*pick.values()))
        save(TMP/'panel.npz',z,time.process_time())
    else:
        run(a.kind,a.left,a.right)
