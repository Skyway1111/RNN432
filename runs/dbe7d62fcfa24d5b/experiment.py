"""Self-noise intervention on fresh ARC M2,2 training. CPU only."""
import ctypes as ct
import hashlib
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import expit, roots_legendre
import torch

from az import tiny
from experiments.tiny_feedback import design

HERE = Path(__file__).resolve().parent
CUT, END, BLOCK, BS = 8192, 16384, 512, 1024
ARMS = 'N L R H F M G J C A plus minus norm half VL BL VH BH turn bend'.split()
LABELS = ('sensitive', 'low', 'high', 'bilateral', 'ordinary')
RELEASE = np.array([[1536, 1536], [0, 0]], np.int32)
FULL = list(range(len(ARMS)))
PROBES = np.array([10240,12288,13312,14080,15360,16384])
FLAGS = '-O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared'.split()
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
torch.set_num_threads(1)


def digest(*arrays):
    h = hashlib.sha256()
    for v in arrays:
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def elements(z, i):
    return {k: a[i] for k, a in z.items()}


@cache
def lookup():
    x, h = roots_legendre(192)
    r = 6*(1+x)
    weight = 6*h*r*np.exp(-.5*r*r)
    n = 32768
    table = np.empty((2*n+1, 2))
    for i in range(-n+1, n, 2048):
        u = np.arange(i, min(n, i+2048))/n
        raw = r*expit((u/(1-abs(u)))[:, None]*r)
        table[n+i:n+i+len(u)] = np.column_stack([raw@weight, (raw*raw)@weight])
    table[0], table[-1] = [0, 0], [np.sqrt(np.pi/2), 2]
    return table


@cache
def build():
    train = tiny._kernel()
    with tempfile.TemporaryDirectory() as d:
        file = Path(d)/'edge.so'
        subprocess.run(['g++', *FLAGS, HERE/'noise.cpp', '-o', file], check=True)
        lib = ct.CDLL(str(file))
    a = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    i = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    lib.inspect.argtypes = [a, ct.c_int, a, a]
    lib.inspect.restype = None
    lib.wedge.argtypes = [a, ct.c_int, ct.c_int, i, a]
    lib.wedge.restype = ct.c_int
    lib.run.argtypes = [ct.c_void_p]+[ct.c_int]*4+[i, a, i]+[a]*5+[i]+[a]*3
    lib.run.restype = None
    return train, lib, lookup()


def support(w):
    """Both tails and each knot of z(y) on the half-planes x=±1. Exact dyadics."""
    nums = [v.as_integer_ratio() for v in w]
    den = max(q for p, q in nums)
    a, b, r, u, v, t, o, h, d, e = [p*(den//q) for p, q in nums]
    def f(x, y):
        return (d-o)*max(0, x)+(e-h)*max(0, y)
    signs = [f(a, b), f(-a, -b)]
    for p in (-1, 1):
        x, y = max(0, a*p), max(0, b*p)
        z, l = r*x+u*y, v*x+t*y
        signs.append(f(z, l))
        if a:
            signs.append(f(0, (a*l-b*z)*(1 if a>0 else -1)))
        if b:
            signs.append(f((b*z-a*l)*(1 if b>0 else -1), 0))
    return int(min(signs)<0)-int(max(signs)>0) if any(signs) else 2


def sides(w):
    return np.fromiter(map(support, w.reshape(-1,10)), dtype=np.int8).reshape(w.shape[:-1])


def score(state):
    w, m, v = state
    k = int(abs(w[:2]).argmax())
    j = 1-k
    p = np.sign(w[k])
    A = abs(w[j])
    D = p*(w[8+j]-w[6+j])
    C = abs(w[k]*(w[8+k]-w[6+k]))
    r = w[2+3*j]
    eta = .04/np.sqrt(2)*.5*.01**(2*CUT/2**20)
    P = eta*C*C/(8192*(np.sqrt(v[2+3*k]/(1-.999**CUT))+1e-8))
    S = support(w)
    group = 3 if S==0 else 1 if A<=.06 else 2 if A>=.55 else 0
    if S==2:
        group = -1
    Z = r-2*A-.10
    forecast = np.array([Z, r-3*A, r+.9*D+.85, .215-A, r-.30, D+1.21])
    q = np.array([1/16,1,4])
    predicted = np.clip(CUT*(3.25/(q*max(P,1e-30)))**.2, CUT, END+1)
    return dict(group=group, k=k, side=S, A=A, D=D, C=C, P=P, r=r, Z=Z,
                labels=np.where(forecast>0, 0, S), time=predicted)


def prefix(seed, w):
    rng = np.random.default_rng(int(seed)+3100000)
    state = np.zeros((2, 3, 10))
    state[:, 0] = w
    train = tiny._kernel()
    out = np.empty((BLOCK, 2, 10))
    for t in range(0, CUT, BLOCK):
        train(t, BLOCK, 2, rng.standard_normal((BLOCK, 2, BS)), state, out, RELEASE)
    assert np.isfinite(state).all()
    return dict(seed=seed, start=w, duo=state, rng=json.dumps(rng.bit_generator.state),
                **score(state[0]))


def draws(lib, p, data, generator):
    n = len(data)
    near = np.empty((2,n*BS))
    cuts = np.empty(n+1, np.int32)
    size = lib.wedge(data,n,int(p),cuts,near)
    z = generator.standard_normal(n)
    u, v = generator.random((2,16*size))
    rho = p*np.sqrt(-2*np.log1p(-u))
    phi = np.pi/4+(2*v-1)*(np.pi/64)
    extra = np.stack([rho*np.cos(phi), rho*np.sin(phi)])
    return cuts, near, extra, z


def run_trial(meta, modes=FULL, alt=False, steps=END-CUT, probe=False):
    train, lib, table = build()
    modes = np.array(modes, np.int32)
    assert len(set(modes))==len(modes) and (modes<len(ARMS)).all() and (modes>=0).all()
    assert (np.diff((modes>=ARMS.index('turn')).astype(int))>=0).all()
    n = len(modes)
    seed, state, k = int(meta['seed']), meta['state'], int(meta['k'])
    p = np.sign(state[0,k])
    rng = np.random.default_rng(seed+4100000)
    if not alt:
        rng.bit_generator.state = json.loads(str(meta['rng']))
    aux = np.random.default_rng(seed+(6100000 if alt else 5100000))
    work = np.tile(state, (n,2,1,1))
    work[:,1,0,1-k] += 2.**-48
    if probe:
        work[:,1] = work[:,0]
    actual = work[0,1,0,1-k]-work[0,0,0,1-k]
    events = np.full((n,7), END+1, np.int32)
    stats = np.zeros(((steps+1023)//1024,n,12))
    trace = np.empty((steps//128,n,10))
    error = np.zeros(2)
    for i in range(0,steps,BLOCK):
        size = min(BLOCK, steps-i)
        data = rng.standard_normal((size,2,BS))
        cuts, near, extra, z = draws(lib, p, data, aux)
        lib.run(train, CUT+i,size,n,k,modes,data,cuts,near,extra,z,table,work,events,
                stats[i//1024],trace[i//128:],error)
    for a in (stats, trace, work, error):
        if not np.isfinite(a).all():
            raise FloatingPointError((seed, 'non-finite result'))
    out = dict(endstate=work[:,0].copy(), twin=work[:,1,0].copy(), events=events, stats=stats,
               error=error, dose=actual, last_rng=json.dumps(rng.bit_generator.state))
    if steps%128==0:
        np.testing.assert_array_equal(trace[-1], work[:,0,0])
    if probe:
        np.testing.assert_array_equal(work[:,0], work[:,1])
        return out, data, cuts, near, extra, z
    out['grid'] = sides(trace)
    if steps==END-CUT:
        out['probe'] = trace[(PROBES-CUT)//128-1].copy()
    return out


def archive(path):
    z = np.load(path)
    flag = z['weak'][:,0]!=z['weak'][:,1]
    selected = np.flatnonzero(flag & z['risk'][:,1])
    return z, selected


def sample(z, i, u=False):
    s = z['duo'][i,int(u)]
    return dict(seed=z['seed'][i], state=s, rng=z['rng'][i], **score(s))


def devset(path, count):
    z, ix = archive(path)
    seed, w, anchor = z['seed'], z['w'], z['anchor']
    build()
    with ThreadPoolExecutor(2) as pool:
        init = stack(list(pool.map(lambda i: prefix(seed[i], w[i]), ix[:count])))
    np.testing.assert_array_equal(init['duo'], anchor[ix[:count],::-1])
    meta = stack([sample(init,i) for i in range(count)])
    return meta, z['final'][ix[:count],1,0]
