"""Runner-up, calibrated wrong and position-matched hard & projected switches."""
from ctypes import CDLL, c_int, c_void_p
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent
TMP = ROOT/'.tmp'
LENGTHS = range(3,11)
WIDTHS = (8,16)
CELLS = [(d,n) for n in LENGTHS for d in WIDTHS]
START, BATCH = 1670000, 1024
STOPS = (128,512)
HARD = 'NZFLIJ'
PAIR = 'BC'
# B,C = pure N2,Z2. K,f,l subtract pair projections. A = first order plus uniform.
MAIN = HARD+PAIR+'KflA'
EXTRA = 'Ruv'  # R independent N, u,v gradient-norm matched versions of f,l.


@cache
def library():
    func = CDLL(str(TMP/'pair.so')).pair
    func.restype = None
    func.argtypes = (c_int, c_int, c_void_p, c_void_p)
    return func


def projections(u):
    u = np.ascontiguousarray(u, dtype=np.float64)
    rows, n = u.shape
    assert 3 <= n <= 10
    out = np.zeros((6, rows, n))
    library()(rows,n,u.ctypes.data,out.ctypes.data)
    return out  # A1, N2, D2, D2_F, D2_L, N2_L


def switches(tail, counts=None):
    n = tail.shape[1]
    order = np.argsort(-tail, axis=1, kind="stable")[:,::-1]
    w = np.take_along_axis(tail, order, axis=1)
    high = w[:,0] > (w[:,3] if n > 3 else 1)-w[:,2]
    # A is the extreme not selected by Z. B is farther from the midpoint among N,Z.
    h = .5*w[:,3] if n>3 else .5
    outer = np.abs(w[:,1]-h) > np.abs(np.where(high,w[:,0],w[:,2])-h)
    y = order[:,1]
    z = np.where(high,order[:,0],order[:,2])
    a = np.where(high,order[:,2],order[:,0])
    b = np.where(outer,y,z)
    first, last = np.minimum(a,b), np.maximum(a,b)
    flags = (last==1, first==n-2, first==0, last==n-1)
    if counts is not None:
        border = (w[:,0]==2*h-w[:,2]) | (np.abs(w[:,1]-h)==np.abs(np.where(high,w[:,0],w[:,2])-h))
        counts += np.array([len(w),np.any(w[:,1:]==w[:,:-1],axis=1).sum(),
                            border.sum(), high.sum(), *(f.sum() for f in flags)],np.int64)
    return dict(zip(HARD,(y,z,*(np.where(f,z,y) for f in flags))))


def targets(x, counts=None, diagnostic=False):
    tail = ndtr(-np.asarray(x,dtype=np.float64))
    y = switches(tail,counts)
    a,b,d,f,l,last = projections(1-tail)
    if diagnostic:
        return y, (a,b,d,f,l,last)
    one = np.eye(x.shape[1])[y['N']]
    y.update(B=b, C=b-d, K=one-d, f=one-f, l=one-l, A=a+1/x.shape[1])
    return y


@cache
def kernel(n, size=40):
    """Integrate the two active last-pair features at zero recurrence and pure Hermite."""
    t, w = np.polynomial.legendre.leggauss(size)
    x, y = (t[:,None]+1)*4.5, (t[None,:]+1)/2
    wt = w[:,None]*w[None,:]*2.25*x*np.exp(-.5*x*x*(1+y*y))/(2*np.pi)
    shape = wt.shape
    panel = []
    for s in (-1,1):
        for r in (-1,1):
            for a,b in [(s*x+np.zeros(shape),r*x*y),(r*x*y,s*x+np.zeros(shape))]:
                panel.append(np.stack((a.ravel(),b.ravel()),1))
    pair = np.concatenate(panel)
    weights = np.tile(wt.ravel(),8)
    a,b = pair.T
    u = np.full((len(a),n),.5)
    u[:,-2:] = ndtr(pair)
    *_,d,p = projections(u)
    test = np.stack([np.sign(b)*(abs(a)-np.sqrt(2/np.pi)),np.sign(b)*a,a*b])
    coeff = np.stack([(test*weights)@v for v in (p,p-d)])
    # Quadratic observed components coincide by permutation symmetry.
    assert np.max(abs(coeff[:,2,-2]-coeff[:,2,-1])) < 1e-12
    return coeff


def zero_force(w, coeff):
    i,r,o = w
    s = np.sign(i)
    p,q = (coeff[:2]@o)
    return (s[:,None]*abs(i)/4)*(p[:,None]+q[:,None]*s)
