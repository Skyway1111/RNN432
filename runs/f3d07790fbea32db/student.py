"""Fixed-budget fitting to winner indices. Strided gradients for the sparse features."""
from functools import cache
import ctypes as ct
import subprocess

import numpy as np
from scipy.optimize import fmin_l_bfgs_b

from data import CACHE, HERE, digest
from learn import I, J, SPECS, pin, raw

EDGES = np.stack([I, J], 1).astype(np.int32)


@cache
def lib():
    src = HERE/'edge.cpp'
    path = CACHE/(digest(np.frombuffer(src.read_bytes(), dtype=np.uint8))+'.so')
    if not path.exists():
        subprocess.run(['g++', '-O3', '-std=c++17', '-march=native', '-ffast-math', '-fPIC',
                        '-shared', str(src), '-o', str(path)], check=True)
    dll = ct.CDLL(str(path))
    i = ct.c_int
    a = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    j = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    dll.design.argtypes = [i, a, a, i, i]
    dll.design.restype = i
    dll.objective.argtypes = [i, j, i, a, a, a, j, a, ct.c_float, ct.c_bool]
    dll.objective.restype = ct.c_double
    return dll


def sparse(x, mode):
    if not mode:
        return np.empty((0, 10), np.float32)
    size = 4*len(x)
    while True:
        c = np.empty((size, 10), np.float32)
        k = lib().design(len(x), x, c, size, mode)
        if k >= 0:
            return c[:k]
        size *= 2


def inv_chol(gram):
    return np.linalg.inv(np.linalg.cholesky(gram+.005*np.eye(len(gram))).T)


class Design:
    def __init__(self, x, method, scale, batch=4096):
        self.n = len(x)
        gate, self.mode = SPECS[method]
        self.d = raw(x[:1], gate).shape[1]
        self.cut = self.d*10
        self.width = self.cut+(360 if self.mode else 0)
        self.f = np.empty((len(x), self.d), np.float32)
        self.offset = np.empty((len(x), 10), np.float32) if scale else 0.
        inv_rms = 1/np.sqrt(np.mean(x*x, axis=1, keepdims=True))
        for start in range(0, self.n, batch):
            r = slice(start, start+batch)
            self.f[r] = raw(x[r], gate)*inv_rms[r]
            if scale:
                self.offset[r] = scale*pin(x[r])*inv_rms[r]
        self.cells = sparse((x*inv_rms).astype(np.float32), self.mode)
        self.R = inv_chol((self.f.T@self.f)/self.n)
        if self.mode:
            g = self.cells[:, 2:]
            self.E = inv_chol(2*(g.T@g)/(45*self.n))

    def transform(self, v, transpose=False):
        d = v[:self.cut].reshape(-1, 10)
        u = (self.R.T if transpose else self.R)@d
        if not self.mode:
            return u.ravel()
        e = v[self.cut:].reshape(-1, 8)@(self.E if transpose else self.E.T)
        return np.r_[u.ravel(), e.ravel()]

    def objective(self, w, y, cap, predict=False):
        d = w[:self.cut].reshape(-1, 10).astype(np.float32)
        e = w[self.cut:].astype(np.float32)
        z = self.f@d
        z += self.offset
        ge = np.zeros_like(e)
        loss = lib().objective(self.n, EDGES, len(self.cells), self.cells, e, ge, y, z, cap, predict)
        if predict:
            return z
        gd = self.f.T@z
        return loss/self.n, np.r_[gd.ravel(), ge].astype(float)/self.n

    def fit(self, y, steps, ridge, cap):
        y = np.ascontiguousarray(y, dtype=np.int32)

        def fg(v):
            w = self.transform(v)
            l, g = self.objective(w, y, cap)
            return l+.5*ridge*(w@w), self.transform(g+ridge*w, True)

        v, loss, log = fmin_l_bfgs_b(fg, np.zeros(self.width), maxiter=steps,
                                     factr=1.e5, pgtol=1e-7)
        assert log['warnflag'] != 2 and np.isfinite(v).all()
        return self.transform(v), (log['nit'], log['funcalls'], loss, np.max(abs(log['grad'])))
