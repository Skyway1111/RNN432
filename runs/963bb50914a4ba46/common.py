"""Native task, fixed permutations, and independent panels."""
from ctypes import CDLL, c_int
from pathlib import Path
from time import process_time as cpu
import hashlib
import numpy as np

root = Path(__file__).resolve().parent
cache = root/'cache'
lib = CDLL(str(cache/'scores.so'))
f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
lib.rnn432_advance.argtypes = [f32, c_int, c_int, c_int, f32]
lib.rnn432_advance.restype = None
lib.score.argtypes = [f32, c_int, f32, f32, i32]
lib.score.restype = None

def digest(a):
    return hashlib.sha256(memoryview(a)).hexdigest()

def gen(seed, steps, n=1024):
    return np.random.default_rng(seed).standard_normal((steps,10,n),dtype='f')

def train(state, t, x):
    assert state.shape == (3,432) and x.shape[1] == 10 and x.shape[2] % 128 == 0
    lib.rnn432_advance(state, t, len(x), x.shape[2], x)

def score(state,x):
    assert x.shape[1:] == (10,1024)
    q = np.empty((len(x),1024),np.float32)
    h = np.empty(1,np.int32)
    lib.score(state, len(x), x, q, h)
    return q, h[0]

def initial(seed):
    s = np.zeros((3,432),np.float32)
    s[0] = np.load(cache/f'i{seed}.npy')
    return s

def exchange(a,b,flip):
    assert a.shape==b.shape and flip.shape==(len(a),1024)
    return np.where(flip[:,None,:],b,a), np.where(flip[:,None,:],a,b)

def clock(h,n):
    a = np.asarray(h)>=n*.75
    k = np.nonzero(a[:-2]&a[1:-1]&a[2:])[0]
    return 512*(int(k[0])+1) if len(k) else (len(a)-1)*512

lib.hits.argtypes = [f32,c_int,f32]
lib.hits.restype = c_int

def hits(s,x):
    assert x.shape[1:]==(10,1024)
    return lib.hits(s,len(x),x)

N = 96
CONTROL = 20
FORK = 10240
LENGTH = 4096
POOL = 24576
LATE = 19456
EARLY = slice(FORK,FORK+LENGTH)
RESERVE = slice(LATE,LATE+LENGTH)
KEY = 5600000
NTEST = 32768

def pressure(s,x):
    return np.stack([score(s,x[k])[0] for k in (EARLY,RESERVE)])

def pack(z):
    assert z.shape==(2,LENGTH,1024)
    return np.packbits(z[0]<z[1],axis=1)

def unpack(mask):
    return np.unpackbits(mask,axis=1).view('?')

def save_mask(tag, packed):
    assert packed.shape==(LENGTH,128) and packed.dtype==np.uint8
    np.save(cache/f'mask-{tag}',packed)
    return digest(packed)

def mask(tag):
    return unpack(np.load(cache/f'mask-{tag}.npy'))
