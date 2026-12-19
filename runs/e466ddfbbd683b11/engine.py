"""ARC three-input CPU learner, forecast and matched training edit."""
from ctypes import CDLL, c_int
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache'
SIGNS = np.array(list(product((-1, 1), repeat=3)))
ORDERS = np.array(list(permutations(range(3))))
WIDTHS = (4, 6, 8, 10, 12, 16)
B = 1024
LIB = CDLL(str(CACHE / 'kernel.so'))
F, D = [np.ctypeslib.ndpointer(t, flags='C_CONTIGUOUS') for t in (np.float32, np.float64)]
LIB.label.argtypes = (c_int,c_int,F)
LIB.evolve.argtypes = (c_int,)*8 + (F,F,D,F,F,D,D)
LIB.derivative.argtypes = (c_int,c_int,F,F,F,F,F)
LIB.bottleneck.argtypes = (c_int,c_int,F,F,F,F)
LIB.double_pressure.argtypes = (c_int,c_int,c_int,F,F,F,F)
for fn in (LIB.double_pressure, LIB.bottleneck, LIB.label, LIB.evolve, LIB.derivative):
    fn.restype = None


def start(seed, d):
    from az import zoo
    w = np.zeros((3,d*(d+4)), np.float32)
    w[0] = zoo.flat(zoo.initialize(seed, (d,3)))
    return w


def width(w):
    d = int(np.sqrt(w.shape[-1]+4))-2
    assert d in WIDTHS and d*(d+4)==w.shape[-1]
    return d


def pack(x, teacher):
    """Rows (steps,n,3) -> (steps,5,n), last two channels labels."""
    steps,n,_ = x.shape
    assert n%16==0
    y = np.empty((steps,5,n), np.float32)
    y[:,:3] = x.transpose(0,2,1)
    for row in y:
        LIB.label(n, 'PQN'.index(teacher), row)
    return y


def iid(seed, steps, teacher):
    x = np.random.default_rng(seed).standard_normal((steps,B,3),dtype=np.float32)
    return pack(x, teacher)


@lru_cache(12)
def angular(seed, steps, power, teacher='P'):
    """Every magnitude draw gets all 48 signed permutations."""
    from scipy.special import ndtri
    from scipy.stats import qmc
    assert steps.bit_count()==1
    u = qmc.Sobol(3,scramble=True,seed=seed).random_base2(power+steps.bit_length()-1)
    y = ndtri(.5+.5*u).astype(np.float32)[:,ORDERS]
    x = (y[:,:,None]*SIGNS.astype(np.float32)).reshape(steps,-1,3)
    return pack(x, teacher)


def derivative(w, x):
    assert x.ndim==2 and x.shape[0]==5 and x.shape[1]%16==0
    ans = np.empty((3,w.size), np.float32)
    LIB.derivative(width(w), x.shape[1], w, x, *ans)
    return ans


@lru_cache(None)
def schedule(peak):
    t = np.arange(16384)
    lr = peak*np.minimum(1.,t/16384)*np.maximum(.01,.01**(2*t/2**20))
    return np.stack([lr,lr/(1-.9**(t+1)),1/np.sqrt(1-.999**(t+1))],1)


def evolve(initial, begin, data, checkpoints, *, peak=.01, block=1, pulse=None, rows=(), dose=None, target=False):
    state = initial.copy()
    d = width(state)
    assert state.shape==(3,d*(d+4))
    steps = block*len(data)
    assert checkpoints[-1]==begin+steps<=16384
    assert data.shape[1]==5 and data.shape[2]%16==0
    assert data.shape[2]==B or data.shape[2]%48==0
    mask = np.zeros(d, np.float32)
    mask[list(rows)] = 1.
    used = 0
    if pulse is None:
        assert dose is None and not mask.any()
        dose = np.zeros(steps)
        pulse = np.zeros((1,5,1), np.float32)
    else:
        used = steps//len(pulse)
        assert used>0 and steps%len(pulse)==0 and pulse.shape[1]==5 and pulse.shape[2]%16==0
        assert dose.shape==(steps,) and mask.any()
        assert not target or pulse.shape[2]%(128 if target==1 else 256)==0
    log = np.zeros((steps,11))
    out = []
    j = 0
    for stop in checkpoints:
        k = stop-begin
        assert k>j and k%block==0 and (not used or k%used==0)
        LIB.evolve(d,begin+j,k-j,block,data.shape[2],used,pulse.shape[2],int(target),state,
                   data[j//block:],schedule(peak),pulse[j//used:] if used else pulse,
                   mask,dose[j:],log[j:])
        out.append(state.copy())
        j = k
    assert np.isfinite(out).all() and np.isfinite(log).all()
    return np.stack(out),log


@lru_cache(6)
def groups(seed, steps, power, teacher, shuffled):
    """Signs first in each batch. Same 6 orders, same examples, optionally broken orbits."""
    v = angular(seed,steps,power,teacher)
    x = v.reshape(steps,5,-1,8).transpose(0,1,3,2).copy()
    if shuffled:
        # At each absolute order sort iid magnitudes before permuting them among sign groups.
        o = np.sort(abs(v[:,:3,::48]),axis=1)
        p = np.random.default_rng(seed+1).random((steps,8,1<<power)).argsort(-1)
        val = np.take_along_axis(o[:,None],p[:,:,None,:],axis=-1)
        opened = x[:,:3].reshape(steps,3,8,-1,6)
        # Original permutations may differ by draw. Keep each destination order and sign.
        rank = abs(opened).argsort(1).argsort(1)
        vals = np.broadcast_to(val.transpose(0,2,1,3)[:,:,:,:,None],opened.shape)
        opened[:] = np.sign(opened)*np.take_along_axis(vals,rank,axis=1)
    return x.reshape(v.shape)
