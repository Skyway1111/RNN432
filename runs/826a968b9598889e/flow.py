"""Batch derivatives, exact teacher substitution and matched release forks."""
from functools import lru_cache

import numpy as np
from scipy.special import softmax

from az import field, teachers
from base import CUT, POST, T, TEACHERS, panel, seed, sobol


class Point:
    def __init__(self, w, x):
        self.model = field.unpack(w.copy(), 16, 10)
        self.x = x
        self.h, self.p = field.states(self.model, x)
        self.open = self.h[1:] > 0

    def back(self, a, mask=None):
        """Jᵀa with one optional intervention on backward gates only."""
        _, r, o = self.model
        if mask is None:
            mask = self.open
        da = np.zeros(16)
        dr = np.zeros_like(r)
        b = a @ o
        for t in range(9, -1, -1):
            b *= mask[t]
            da += self.x[:, t] @ b
            if t:
                dr += b.T @ self.h[t]
                b = b @ r
        return np.concatenate([da, dr.ravel(), (a.T @ self.h[-1]).ravel()])/len(a)

    def ggn(self, d):
        a, r, o = field.unpack(d, 16, 10)
        h = self.h
        dh = np.zeros_like(h[0])
        for t in range(10):
            dh = (dh @ self.model.Wh.T+self.x[:, t:t+1]*a+h[t] @ r.T)*self.open[t]
        v = dh @ self.model.Wo.T+h[-1] @ o.T
        return self.back(self.p*(v-(self.p*v).sum(1, keepdims=True)))


def labels(x):
    y = teachers.labels(x)
    return np.eye(10)[np.stack([y[a] for a in TEACHERS])]


def inverse(v, age):
    return 1/(np.sqrt(v/(1-.999**age))+1e-8)


def step(state, g, t, fixed=None):
    w, m, v = state
    age = CUT+t+1
    m = .9*m+.1*g
    v = .999*v+.001*g*g
    p = inverse(v, age) if fixed is None else fixed
    eta = POST[t]
    w = (1-.001*eta)*w-eta*p*m/(1-.9**age)
    return np.stack([w, m, v])


@lru_cache(24)
def design(s, power):
    x = sobol(s, power)
    return x, labels(x)


def population(i, power=13):
    for t in range(T):
        yield design(panel(i, 100+t), power)


def batches(i, stream, length):
    import torch
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(seed(i, stream))
    for _ in range(length):
        x = torch.randn(1024, 10, generator=rng).double().numpy()
        yield x, labels(x)


def crossed(cut, inputs, fixed=False, save_force=False):
    """Axes U, arm (A, B_Z, B_N), time. After T all branches learn U."""
    start = np.stack([cut["A"], cut["B"], cut["B"]])
    st = np.stack([start, start])
    p = inverse(cut["A"][2], CUT) if fixed else None
    history, force = [st[:, :, 0].copy()], []
    for t, (x, y) in enumerate(inputs):
        forces = []
        for u, arms in enumerate(st):
            a = Point(arms[0, 0], x)
            ga = a.back(a.p-y[u])
            ua = a.back(y[u]-y[1-u]) if t < T else None
            arms[0] = step(arms[0], ga, t, p)
            for v in (0, 1):
                b = Point(arms[1+v, 0], x)
                if u == v or t >= T:
                    g = b.back(b.p-y[u])
                else:
                    # g_U(A) + g_V(B) - g_V(A)
                    g = b.back(b.p-y[v])-ua
                    if save_force:
                        forces.append(b.back(y[u]-y[v])-ua)
                arms[1+v] = step(arms[1+v], g, t, p)
        history.append(st[:, :, 0].copy())
        if save_force and t < T:
            force.append(forces)
    out = dict(w=np.stack(history, axis=2), last=st[:, :, 1:])
    if save_force:
        out["edit"] = np.stack(force, axis=1)
    return out
