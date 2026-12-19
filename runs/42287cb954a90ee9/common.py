"""Shared experiment coordinates. Raw arrays use ARC input, recurrence and both outputs."""
import ctypes as ct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)
AGE, END = 8192, 4096
CHECK = np.array([64, 256, 1024, 2048, END], np.int32)
SIG = np.array([1., -1.])
B = 1024
# k selects the minibatch construction in train.cpp. V uses the same normal residual as D.
ARMS = {
    "N": (0, .9, .999),
    "D": (1, .9, .999),
    "V": (2, .9, .999),
    "F": (0, .7, .999),
    "L": (0, .99, .999),
    "Q": (0, .9, .99),
    "H": (0, .9, .9999),
    "FD": (1, .7, .999),
    "LD": (1, .99, .999),
    "Z": (0, .5, .999),
    "M": (3, .9, .999),
    "P": (4, .9, .999),
    "MPair": (5, .9, .999),
    "PPair": (6, .9, .999),
    "I": (7, .9, .999),
    "W": (8, .9, .999),
    "U": (9, .9, .999),
    "Whalf": (10, .9, .999),
    "FM": (3, .7, .999),
    "FP": (4, .7, .999),
    "LM": (3, .99, .999),
    "LP": (4, .99, .999),
    "FW": (8, .7, .999),
    "LW": (8, .99, .999),
    "C0": (11, .9, .999),
    "C2": (12, .9, .999),
    "Cneg": (13, .9, .999),
    "C50": (14, .9, .999),
    "Clin": (15, .9, .999),
}
CORE = list(ARMS)
BIAS = ['Db','Da','Ds','Dt']
ARMS.update({name:(16+i,.9,.999) for i,name in enumerate(BIAS)})
NAMES = list(ARMS)
PERM = np.array([[0,1,2,3,4,5,6,7,8,9], [1,0,5,4,3,2,7,6,9,8]])
F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


def library(stem):
    return ct.CDLL(str(CACHE / (stem + ".so")))


def rate(t):
    return .04 / np.sqrt(2.) * np.minimum(t/16384, 1.) * np.maximum(.01**(2*t/1048576.), .01)


def permutation(w):
    return PERM[(w[..., 0] < 0).astype(int)]


def canon(w, perm=None):
    w = np.take_along_axis(w, permutation(w) if perm is None else perm, -1)
    p, q, r, t, u, v, g, h, i, j = np.moveaxis(w, -1, 0)
    return np.stack([p, -q, g-i, j-h, r, t, u, v], -1)


def decode(state):
    w, m, v = np.moveaxis(state, -2, 0)
    ix = permutation(w)
    m = np.take_along_axis(m, ix, -1)
    v = np.take_along_axis(v, ix, -1)
    mu = np.take_along_axis(w, ix, -1)
    return (canon(w, ix), np.concatenate([m[..., :2]*SIG, m[..., 6:8]*SIG, m[..., 2:6]], -1),
            v[..., [0,1,6,7,2,3,4,5]], (mu[..., 6:8]+mu[..., 8:])/2, ix)


def encode(x, mu, ix):
    a, d = x[..., :2]*SIG, x[..., 2:4]*(SIG/2)
    raw = np.concatenate([a, x[..., 4:], mu+d, mu-d], -1)
    return np.take_along_axis(raw, ix, -1)


def geometry(x):
    """S, column centers, lower/upper gate roots and logit overlap."""
    a = x[..., :2]
    slope = a*x[..., 2:4]
    S = slope.sum(-1, keepdims=True)
    lo = -a*x[..., 4:6]/a[..., 0:1]
    hi = a*x[..., 6:8]/a[..., 1:2]
    c = (slope[..., :1]*lo+slope[..., 1:]*hi)/S
    lam = (hi-lo)*slope.prod(-1, keepdims=True)/S
    return S, c, lo, hi, lam


def eligible(x):
    _, _, lo, hi, _ = geometry(x)
    return (x[..., :4] > 0).all(-1) & ((lo < SIG) & (SIG < hi)).all(-1)


def width(x):
    _, _, lo, hi, _ = geometry(x)
    return np.where((x[..., :4] > 0).all(-1, keepdims=True), (hi-lo).clip(-32,32), -32.)


def legendre(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x+1)*((b-a)/2)+a, w*((b-a)/2)
