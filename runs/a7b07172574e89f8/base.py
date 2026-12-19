"""Local harness. Read the pinned training kernel and geometry into a private cache."""
import ctypes as ct
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np

PIN = 'd28aa4debf318056f5026a8d148f140c33fb5b30'
PRIOR = 'runs/483ecaee66453f1f/'
ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'.cache'
PILOT = CACHE/'pilot'
REF = CACHE/PIN
A,B,C,K,L,J,D,E = range(8)
START, WARM = 1536, 16384
RATE = .04/np.sqrt(2)
STAR = -(np.sqrt(2)-1)/np.sqrt(1-(np.sqrt(2)-1)**2)
DEV = 2218000
LOW = 2200000
BOOT = 2217999

def prior():
    names = ['loop.cpp','edits.h','window.h','field.h','geometry.py','model.py']
    if all((REF/p).exists() for p in names):
        return
    db = os.getenv('RNN432_DB')
    git = ['git', '--git-dir='+str(Path(db).parent)] if db else ['git']
    files = subprocess.check_output([*git, 'archive', PIN, *[PRIOR+n for n in names]])
    REF.mkdir(exist_ok=True,parents=True)
    with tarfile.open(fileobj=io.BytesIO(files)) as tar:
        for name in names:
            (REF/name).write_bytes(tar.extractfile(PRIOR+name).read())

prior()
sys.path.insert(0,str(REF))
import model as ref
import geometry
rng, table, from_flat, oriented = ref.rng, ref.table, ref.from_flat, ref.oriented
I,P=ct.c_int,ct.c_void_p

@cache
def lib():
    src=ROOT/'race.cpp'
    flags=['-std=c++17','-O3','-march=native','-ffast-math','-fopenmp-simd','-mprefer-vector-width=512',
           '-fPIC','-shared']
    key=hashlib.sha256(src.read_bytes()+str((flags,PIN)).encode()).hexdigest()
    binary=CACHE/(key+'.so')
    if not binary.exists():
        subprocess.run(['g++',*flags,'-I',str(REF),str(src),'-o',str(binary)],check=True)
    dll=ct.CDLL(str(binary))
    for name,types in [('native',[I,I,P,P,P]),('moments',[I,I,P,P,P,P]),('evolve',[I,I,I,P,P,P,P]),
                       ('sim',[I,I,I,P,P,P,P]),('branch',[I,I,I,I,P,P,P,P,P]),
                       ('gradients',[I,I,P,P,P])]:
        f=getattr(dll,name)
        f.argtypes=types
        f.restype=None
    return dll

ref.lib=lib
native, moments, evolve = ref.native, ref.moments, ref.evolve

def parallel(fn,jobs):
    lib()
    with ThreadPoolExecutor(2) as workers:
        return list(workers.map(fn,jobs))

def eta(t):
    return RATE*np.minimum(1,t/WARM)*np.maximum(.01,.01**(2*t/1048576))

def first(mask):
    return int(mask.argmax()) if mask.any() else len(mask)

def episodes(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return edges[::2],edges[1::2]

def stack(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}

def cat(parts):
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

def digest(data):
    h=hashlib.sha256()
    for k in sorted(data):
        a=data[k]
        h.update(k.encode())
        h.update(str((a.shape,a.dtype)).encode())
        h.update(np.ascontiguousarray(a).data)
    return h.hexdigest()

def save(path,data):
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(path,**data)
    print(path.name,digest(data),path.stat().st_size,flush=True)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)

def exact(data,refdata,keys=None):
    for k in keys or data.keys():
        np.testing.assert_array_equal(data[k],refdata[k],err_msg=k)

def gradient(w,xy):
    w=np.ascontiguousarray(np.atleast_2d(w),dtype='d')
    xy=np.ascontiguousarray(xy,dtype='d')
    assert w.shape==(len(w),8) and xy.shape==(len(xy),2,1024)
    out=np.empty((len(w),len(xy),9))
    lib().gradients(len(w),len(xy),w.ctypes.data,xy.ctypes.data,out.ctypes.data)
    return out

def sim(s,t,n,noise,mode=0):
    s=s.copy(order='C')
    path=np.empty((n+1,3,8))
    assert noise.flags.c_contiguous and noise.shape==(n,26) and noise.dtype==s.dtype==np.float64
    path[0]=s
    lib().sim(t,n,mode,table().ctypes.data,noise.ctypes.data,s.ctypes.data,path[1:].ctypes.data)
    assert np.isfinite(path).all()
    return path

def branch(states,t,gen,n,modes=None,duration=0,tape=None):
    states=np.ascontiguousarray(states,dtype='d')
    count=len(states)
    if modes is None:
        modes=np.zeros(count,dtype=np.int32)
    modes=np.ascontiguousarray(modes,dtype=np.int32)
    assert modes.shape==(count,) and states.shape==(count,3,8) and 0<=duration<=n
    paths=np.empty((count,n+1,3,8))
    paths[:,0]=states
    changes=np.zeros((count,n))
    if tape is not None:
        changes[:,:duration]=tape
    for i in range(0,n,512):
        length=min(512,n-i)
        xy=gen.standard_normal((length,2,1024))
        arg=np.array([i,n,duration],dtype=np.int32)
        lib().branch(t+i,length,count,0,arg.ctypes.data,xy.ctypes.data,modes.ctypes.data,
                     paths.ctypes.data,changes.ctypes.data)
    assert np.isfinite(paths).all()
    return paths,changes
