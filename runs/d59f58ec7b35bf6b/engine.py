"""CPU optimizer and gate-normal controls."""
import ctypes as ct

import numpy as np

from cube import CACHE, CENSOR, H, L, SIGNS, prefix, unpack

f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
lib = ct.CDLL(str(CACHE/'kernel.so'))
lib.gradient.argtypes = [ct.c_int, f64, ct.c_int, f64, i32]
lib.gradient.restype = None
lib.run.argtypes = [ct.c_int]*6+[ct.c_double, f64, f64, f64, f64]
lib.run.restype = None


def schedule(n=65536):
    t = np.arange(n, dtype=float)
    a = .02*np.minimum(t/16384, 1)*np.maximum(.01, .01**(2*t/2**20))
    return np.column_stack((a, a/(1-.9**(t+1)), 1/np.sqrt(1-.999**(t+1))))


RATES = schedule()


def grad(w, teacher):
    w = np.ascontiguousarray(w)
    assert w.shape == (len(w), 32)
    g, code = np.empty_like(w), np.empty((len(w), 2), np.int32)
    lib.gradient(len(w), w, teacher, g, code)
    return g, code


def state(w):
    v = np.zeros((len(w), 3, 32))
    v[:, 0] = w
    e = np.zeros((len(w), 41))
    e[:, 0] = CENSOR
    return v, e


def run(v, e, end=1024, teacher=1, begin=0, block=1, steer=0, dose=0., normal=None):
    assert v.shape == (len(v), 3, 32) and e.shape == (len(v), 41) and block > 0
    if normal is None:
        assert not dose
        normal = np.empty((len(v), 32))
    assert 0 <= begin <= end <= len(RATES) and normal.shape == (len(v), 32)
    lib.run(len(v), begin, end, teacher, block, steer, dose, v, RATES, normal, e)


def event(e):
    bands = e[:, 1].astype(int)
    bit = (bands[:, None] >> np.arange(16)) & 1
    loc = bit.argmax(1)
    ext = (e[:, 2, None].astype(int) >> np.arange(4)) & 1
    return e[:, 0].astype(int), np.where(bands, loc, np.where(ext.any(1), 4*ext.argmax(1), -1))


def distances(w):
    a = w[:, None, :4]
    q = prefix(w)[2]
    delta = np.maximum(L*abs(a)-abs(q), abs(q)-H*abs(a))
    return delta.swapaxes(1, 2).reshape(len(w), 16)


def normal(w, key, ref=None):
    """Gradient of signed distance to the chosen band, in preactivation units."""
    a, r, _ = unpack(w)
    h, k, q = prefix(w)
    i, p = key//4, key%4
    ix = np.arange(len(w))
    v = np.zeros_like(w)
    dq = np.zeros_like(a)
    h, k = h[ix, p], k[ix, p]
    if ref is None:
        ref = w
    z = prefix(ref)[2][ix, p, i]
    # Which side to enter from is determined before learning.
    side = np.where(abs(z) < L*abs(ref[ix, i]), 1., -1.)
    dq[ix, i] = side*np.where(q[ix, p, i] >= 0, 1., -1.)
    dk = (dq[:, None]@r)[:, 0]*(k > 0)
    dh = (dk[:, None]@r)[:, 0]*(h > 0)
    v[ix, i] = -side*np.where(side == 1., L, H)*np.sign(a[ix, i])
    v[:, :4] += SIGNS[p, :1]*(6/9)*dh+SIGNS[p, 1:]*dk
    v[:, 4:20] = (dq[:, :, None]*k[:, None]+dk[:, :, None]*h[:, None]).reshape(-1, 16)
    return v


def forecast(w, block=16, *, steer=0, dose=0., normal=None, part=0):
    v, e = state(w)
    run(v, e, teacher=part, block=block, steer=steer, dose=dose, normal=normal)
    return e


def select(w, e):
    time, key = event(e)
    fallback = distances(e[:, 9:]).argmin(1)
    which = np.where(time < CENSOR, key, fallback)
    return which, normal(e[:, 9:], which, w)

lib.factors.argtypes = [ct.c_int]*5+[f64, f64, f64]
lib.factors.restype = None


def expand(x):
    if x.shape[-1] == 24:
        a, b, w, o = np.split(x, (4, 8, 12), -1)
    else:
        a = np.broadcast_to([1., 1., -1., -1.], (*x.shape[:-1], 4))
        b = x[..., [0, 1, 1, 0]]
        w = x[..., 2:6]
        c = x[..., [6, 7, 7, 6]]*[1., 1., -1., -1.]
        o = np.concatenate([c, c*0, -c], -1)
    r = b[..., :, None]*w[..., None, :]
    return np.concatenate([a, r.reshape(*a.shape[:-1], 16), o], -1)


def factors(v, end=8192, teacher=1, begin=0):
    assert 0 <= begin <= end <= len(RATES)
    assert v.shape[1] == 3 and v.shape[2] in (8, 24)
    last = np.empty((len(v), v.shape[2]))
    lib.factors(len(v), begin, end, teacher, 1 if v.shape[2] == 24 else 2, v, RATES, last)
    return last

lib.centered.argtypes = [ct.c_int]*4+[f64]*4
lib.centered.restype = None


def coords(x, center):
    r = .9/(1+np.exp(-x[..., 0]))
    y = np.empty((*x.shape[:-1], 8))
    y[..., 0], y[..., 1] = 1., r
    for t in range(2):
        b = x[..., 3+t]
        a = x[..., 1+t]-center*b
        y[..., 5 if t else 2] = (b-r*a)/(1-r)
        y[..., 4 if t else 3] = (a-b)/(1-r)
    y[..., 6:] = x[..., 5:]
    return y


def centered(v, center, end=8192, teacher=1, begin=0):
    assert 0 <= begin <= end <= len(RATES)
    assert v.shape == (len(v), 3, 7) and center.shape == (len(v),)
    last = np.empty((len(v), 7))
    lib.centered(len(v), begin, end, teacher, v, RATES, center, last)
    return last


lib.channel.argtypes = [ct.c_int]*4+[f64]*6
lib.channel.restype = None


def with_channel(x, d):
    net = expand(x[..., :24])
    net[..., 4:20] += x[..., 24:25]*d.reshape(-1, 16)
    return net


def channel(v, d, end=8192, teacher=1, begin=0, late=None, grid=None):
    assert 0 <= begin <= end <= len(RATES)
    assert v.shape[1:] == (3, 25) and d.shape == (len(v), 4, 4)
    last = np.empty((len(v), 25))
    late = d if late is None else late
    assert late.shape == d.shape
    grid = np.tile([6/9, L, H], (len(v), 1)) if grid is None else grid
    assert grid.shape == (len(v), 3)
    lib.channel(len(v), begin, end, teacher, v, np.ascontiguousarray(d), np.ascontiguousarray(late),
                RATES, last, grid)
    return last


lib.gaussian.argtypes = [ct.c_int]*3+[f64]*4
lib.gaussian.restype = None


def gaussian(v, data, teacher=1, begin=0):
    assert v.shape == (3, 32) and data.shape[1:] == (3, 1024)
    assert len(data)+begin <= len(RATES)
    g = np.empty(32)
    lib.gaussian(begin, len(data), teacher, v, data, RATES, g)
    return g
