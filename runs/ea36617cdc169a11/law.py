"""Split projection and steep-limit regression-free stability test."""
import numpy as np
from scipy.special import zeta
from scipy.optimize import brentq

from az import centers as c

BULK = np.pi**1.5 / 12
C = 3 * zeta(3) / (8 * np.pi)


def basis(theta):
    a, b, p, q = theta[:, :4].T
    A, B, lam, ctr = c.coord(theta)
    S = A + B
    T = np.zeros((len(a), 2, 8))
    T[:, 0, 0], T[:, 0, 1] = 1/a, -1/b
    T[:, 1, 2], T[:, 1, 3] = 1/p, -1/q
    H = np.stack([ctr * np.c_[B, -A], -lam], -1) / S[:, None, None]
    R = np.zeros_like(T)
    R[:, 0, 4], R[:, 0, 6] = -a*p/S, a*q/S
    R[:, 1, 5], R[:, 1, 7] = -b*p/S, b*q/S
    return T, H, R


def project(theta, D, velocity):
    """Constrain both centers. Return the log-ratio metric and its covector."""
    T, H, R = basis(theta)
    L = (T**2 * D[:, None]).sum(2)
    K = (R**2 * D[:, None]).sum(2)
    hu = H.transpose(0, 2, 1) / K[:, None]
    G = np.eye(2) / L[:, None] + hu @ H
    b = (T * velocity[:, None]).sum(2) / L - (hu @ (R @ velocity[..., None]))[..., 0]
    return G, b


def ratio(A, B, lam):
    z = np.log(A/B)
    S = A+B
    cost = C * (2*np.cosh(z)-1) / S
    tail = cost[:, None] / lam**2
    g = (BULK/S + cost * (1/lam).sum(1))/S
    r = 2*C*np.sinh(z)/S * (1/lam).sum(1)
    return g, r, tail


def stiffness(S, lam, dose=1):
    """First-order cold covector on the symmetric orbit. λ is scalar per state."""
    S, lam = np.broadcast_arrays(S, lam)
    h = np.zeros((*S.shape, 2, 2))
    h[..., 0, 0] = -4*dose - .5 - S/(4*lam)
    h[..., 1, 1] = -4*dose - 1
    h[..., 0, 1] = h[..., 1, 0] = BULK*lam/(4*C) + .5 - 4*dose
    return h*(C/(S*lam))[..., None, None]


def critical(S, dose=1):
    def root(l):
        return BULK*l/(4*C)+.5-4*dose-np.sqrt((4*dose+.5+S/(4*l))*(4*dose+1))
    return brentq(root, .01, 256.)


def ideal(theta):
    T, H, R = basis(theta)
    N = H @ T + R
    return c.FREQUENCY / np.sqrt((N**2).sum(1))


def covector(theta, dose=1, exact=False):
    D = ideal(theta)
    A, B, lam, _ = c.coord(theta)
    J = c.jac(theta)
    T, H, R = basis(theta)
    if exact:
        grad = c.flux(theta, n=56)[0]
        g, r, tail = (grad[:, 0]*A + grad[:, 1]*B)/(A+B), (grad[:, 1]-grad[:, 0])*A*B/(A+B), grad[:, 2:4]
    else:
        g, r, tail = ratio(A, B, lam)
    force = g[:, None]*J[:, :2].sum(1) - dose*r[:, None]*T.sum(1) + (tail[:, :, None]*J[:, 2:4]).sum(1)
    return project(theta, D, D*force)


def symmetric(S, lam, x=0., y=0.):
    S, lam, x, y = [u.ravel() for u in np.broadcast_arrays(S, lam, x, y)]
    a = np.sqrt(S/4)
    A = S/(1+np.exp(-x-y))
    z = np.zeros((len(S), 8))
    z[:, 0], z[:, 1] = a*np.exp(x/2), a*np.exp(-x/2)
    z[:, 2:4] = 1.
    return c.rebuild(z, A, S-A, np.c_[lam, lam], np.tile([1., -1.], (len(S), 1)))


def derivative(S, lam, dose=1, exact=False, eps=1.e-5):
    u = []
    for i, j in [(eps, 0), (0, eps)]:
        Gp, bp = covector(symmetric(S, lam, i, j), dose, exact)
        Gm, bm = covector(symmetric(S, lam, -i, -j), dose, exact)
        u.append((bp-bm)/(2*eps))
    return np.stack(u, -1)
