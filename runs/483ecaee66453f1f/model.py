import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
A,B,C,K,L,J,D,E = range(8)
T0, WARM = 1536, 16384
I, P = ct.c_int, ct.c_void_p


@cache
def lib():
    WORK.mkdir(exist_ok=True)
    source = ROOT/'loop.cpp'
    flags = ['-std=c++17', '-march=native', '-O3', '-fopenmp-simd', '-ffast-math',
             '-mprefer-vector-width=512', '-fPIC', '-shared']
    path = WORK/(sha256(source.read_bytes()+b"".join(f.read_bytes() for f in sorted(ROOT.glob("*.h")))+str(flags).encode()).hexdigest()+'.so')
    if not path.exists():
        subprocess.run(['g++', *flags, source, '-o', path], check=True)
    dll = ct.CDLL(str(path))
    dll.native.argtypes = [I, I, P, P, P]
    dll.native.restype = None
    dll.moments.argtypes = [I,I,P,P,P,P]
    dll.moments.restype = None
    dll.evolve.argtypes = [I,I,I,P,P,P,P]
    dll.evolve.restype = None
    dll.search_window.argtypes = [I,I,I,P,P,P]
    dll.search_window.restype = I
    dll.choose.argtypes = [I,I,P,P]
    dll.choose.restype = I
    dll.variant.argtypes = [I,I,I,P,P,P,P,P]
    dll.variant.restype = None
    dll.pulse.argtypes = [I,I,I,I,P,P,P,P]
    dll.pulse.restype = None
    dll.matched.argtypes = [I,I,I,I,I,P,P,P,P]
    dll.matched.restype = None
    return dll


def rng(seed, stage):
    return np.random.default_rng([int(seed),stage])


def parallel(fn, args):
    lib()
    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(fn,args))


def from_flat(w, j=0, p=1):
    k = 1-j
    w = np.array(w)
    if w.shape == (10,):
        w = np.stack((w, np.zeros(10), np.zeros(10)))
    s = w[:, [j,k,2+2*k+j,2+3*k,2+3*j,2+2*j+k,8+j,8+k]].copy()
    s[0, [D,E]] -= w[0, [6+j,6+k]]
    s[:2,[A,B,D,E]] *= p
    return s


def oriented(s):
    j = int(abs(s[0,A]) >= abs(s[0,B]))
    p = 1 if s[0,1-j] > 0 else -1
    z = s[:, [B,A,J,L,K,C,E,D]].copy() if j else s.copy()
    z[:2,[A,B,D,E]] *= p
    return j,p,z


def native(s, t, end, gen, path=False):
    s = s.copy(order='C')
    assert s.shape == (3,8) and s.dtype == np.float64
    traj = np.empty((end-t+1,3,8)) if path else None
    if path:
        traj[0] = s
    for step in range(t,end,512):
        n = min(512, end-step)
        xy = gen.standard_normal((n,2,1024))
        lib().native(step, n, xy.ctypes.data, s.ctypes.data,
                     traj[step-t+1:].ctypes.data if path else None)
    assert np.isfinite(s).all()
    return traj if path else s


@cache
def table():
    import scipy.special as special
    x,w = special.roots_legendre(96)
    a = np.arange(4096) / (4096 - np.arange(4096))
    h = np.minimum(12., 44./np.maximum(a,1))[:,None]/2
    u = h*(x+1)
    f = special.expit(-u*a[:,None])
    d = (w*h*u*u*np.exp(-.5*u*u))*f
    return np.vstack((np.column_stack((d.sum(1),(d*u*f).sum(1),(d*u).sum(1))),np.zeros(3)))


def moments(w,precise=False,noise=None):
    w=np.ascontiguousarray(np.atleast_2d(w),dtype=np.float64)
    if noise is None:
        noise=np.zeros((len(w),24))
    out=np.empty((len(w),26))
    assert w.shape[1]==8 and noise.shape==(len(w),24) and noise.flags.c_contiguous
    lib().moments(len(w),precise,w.ctypes.data,table().ctypes.data,noise.ctypes.data,out.ctypes.data)
    return out[:,:9],out[:,9:18],out[:,18:]


def evolve(s,t,n,gen,mode=0):
    xy=gen.standard_normal((n,24)) if mode!=1 else np.zeros((n,24))
    s=s.copy(order='C')
    path=np.empty((n+1,3,8))
    path[0]=s
    lib().evolve(t,n,mode,table().ctypes.data,xy.ctypes.data,s.ctypes.data,path[1:].ctypes.data)
    assert np.isfinite(path).all()
    return path


def search(s,gen,late):
    s=s.copy(order='C')
    info=np.zeros(12)
    for t in range(T0,15849,512):
        xy=gen.standard_normal((min(512,15849-t),2,1024))
        step=lib().search_window(t,len(xy),late,xy.ctypes.data,s.ctypes.data,info.ctypes.data)
        if step:
            assert np.isfinite(s).all()
            return step,s,info
    raise RuntimeError('unterminated cut search')


def variant(s,t,xy,mode=0,force=None):
    n=len(xy)
    path=np.empty((n+1,3,8))
    path[0]=s
    s=path[0].copy()
    if force is None:
        assert mode<6
    else:
        force=np.ascontiguousarray(force,dtype=np.float64)
        assert len(force)==n
    dose=np.empty(n)
    lib().variant(t,n,mode,xy.ctypes.data,s.ctypes.data,path.ctypes.data,
                  force.ctypes.data if force is not None else None,dose.ctypes.data)
    assert np.isfinite(path).all()
    return path,dose


def pulse(s,t,xy,dose,duration=128,mode=1,tape=None):
    n=len(xy)
    path=np.empty((n+1,3,8))
    path[0]=s
    path[0,0,A]-=dose
    log=np.zeros((duration,3))
    if tape is not None:
        tape=np.ascontiguousarray(tape,dtype=np.float64)
        assert len(tape)>=duration
    else:
        assert mode not in (4,5,6,10,11,12)
    lib().pulse(t,n,duration,mode,xy.ctypes.data,path.ctypes.data,
                tape.ctypes.data if tape is not None else None,log.ctypes.data)
    assert np.isfinite(path).all()
    return path,log


def matched(ss,ts,xy,dose,duration=128,mode=0):
    n=len(xy)
    assert n>=duration
    path=np.empty((2,n+1,3,8))
    path[:,0]=ss
    path[:,0,0,A]-=dose
    log=np.zeros(duration)
    lib().matched(*map(int,ts),n,duration,mode,xy.ctypes.data,path[0].ctypes.data,
                  path[1].ctypes.data,log.ctypes.data)
    assert np.isfinite(path).all()
    return path,log
