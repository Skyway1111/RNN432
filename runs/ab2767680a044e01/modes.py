"""Predict the effect of removing part of Adam's first moment at update 4096."""
from functools import cache

import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtri
from scipy.stats import qmc

from az import field, response

AGE, DIM = 4096, 432
TIMES = (1, 2, 4, 8, 16, 32, 64)
RATES = np.array([.01 * (min(1., t/16384) * max(.01, .01**(2*t/2**20)))
                  for t in range(AGE, AGE+TIMES[-1])])
NORM = np.linalg.norm
ARMS = ('N', 'Z', 'cutF', 'cutS', 'revF', 'revS', 'haarF', 'haarS', 'condF', 'condS',
        'stepF', 'energyF', 'uniformF', 'diagF', 'scrambleF', 'D', 'C', 'DcutF', 'DcutS')
METHODS = ('H', 'uniform', 'diagonal', 'scramble', 'inertia')
BLIND = ('copy', 'slow', 'signal', 'mean', 'inertia')


@cache
def grid(seed, power):
    return ndtri(qmc.Sobol(10, scramble=True, seed=seed).random_base2(power))


def kernel(lam):
    """Responses of ΔW/s to initial s*m, constant s*g and initial W/s."""
    # Eliminate u_t using q_t u_t = d_t z_(t-1) - z_t - wd*η_t W0/s.
    past = current = np.zeros((3, len(lam)))
    last_q = 1.
    last_d = last_lr = 0.
    rows = []
    for t, lr in enumerate(RATES, 1):
        q = lr/(1-.9**(AGE+t))
        d = 1-.001*lr
        b = .9*q/last_q if t > 1 else 0.
        new = (d+b-.1*q*lam)*current-b*last_d*past
        if t == 1:
            new[0] -= .9*q
        new[1] -= .1*q
        new[2] += .001*(b*last_lr-lr)
        if t in TIMES:
            rows.append(new)
        past, current = current, new
        last_q, last_d, last_lr = q, d, lr
    return np.stack(rows)


def random_split(u, k, share, rng):
    """Haar rank k, and the same law conditional on ||projected u||² / ||u||²."""
    v = rng.normal(size=len(u))
    v -= u*((v @ u)/(u @ u))
    v *= NORM(u)/NORM(v)

    def piece(c):
        return c*u + np.sqrt(c*(1-c))*v

    return piece(rng.beta(k/2, (len(u)-k)/2)), piece(share)


def predict(i, state, check=False):
    w, m, v = state
    model = field.unpack(w, 16, 10)
    s = response.scale(v, AGE)
    u = s*m
    H, K = response.curvature(model, grid(1805000, 13))
    A, B = H*s*s[:, None], K*s*s[:, None]
    B *= A.trace()/B.trace()
    lam, Q = eigh(A)
    vals, U = eigh(B)
    k = int((lam*RATES.sum() >= 1).sum())
    assert 0 < k < DIM
    F = Q[:, -k:].T.copy()
    fast = (F @ u) @ F
    slow = u-fast
    rng = np.random.default_rng(1819004 if i == -1 else 1804000+i)
    haar, cond = random_split(u, k, (fast @ fast)/(u @ u), rng)
    signs = rng.choice([-1., 1.], DIM)
    perm = np.argsort(A.diagonal())
    diag = np.zeros_like(u)
    diag[perm[-k:]] = u[perm[-k:]]
    topK = U[:, -k:]
    edits = dict(N=u, Z=np.zeros_like(u), cutF=slow, cutS=fast, revF=u-2*fast, revS=u-2*slow,
                 haarF=u-haar, haarS=haar, condF=u-cond, condS=cond,
                 stepF=u-fast*(NORM(s*slow)/NORM(s*fast)), energyF=u-fast*(NORM(slow)/NORM(fast)),
                 uniformF=u-topK @ (topK.T @ u), diagF=u-diag, scrambleF=u-signs*((F @ (u*signs)) @ F),
                 D=u, C=np.zeros_like(u), DcutF=slow, DcutS=fast)
    assert tuple(edits) == ARMS
    moments = np.stack(list(edits.values()))/s
    moments[[0, ARMS.index('D')]] = m
    for piece in (fast, haar, cond):
        assert abs(piece @ (u-piece)) < 1e-11*(u @ u)
    np.testing.assert_allclose([NORM(cond), NORM(u-cond)], [NORM(fast), NORM(slow)], rtol=1e-10)
    np.testing.assert_allclose(NORM(s*(u-edits['stepF'])), NORM(s*slow), rtol=1e-10)

    # Each effect is N minus the checkpoint reached with this component deleted.
    parts = np.stack([fast, slow])
    coeff = kernel(lam)
    inert = kernel(np.zeros(1))

    def effect(basis, coeff):
        return (coeff[:, :1] * (parts @ basis)) @ basis.T * s

    effects = np.stack([effect(Q, coeff), effect(U, kernel(vals)), kernel(A.diagonal())[:, :1]*parts*s,
                        effect(Q*signs[:, None], coeff), inert[:, :1]*parts*s])
    x = grid(1805200, 15)
    _, p = field.states(model, x)
    p[np.arange(len(x)), np.argsort(x, axis=1)[:, -2]] -= 1
    g = response.gradients(model, x, p[:, None])[0]
    b = ((coeff[:, 2]*(w/s @ Q)) @ Q.T)*s + effects[0].sum(1)
    drift = -RATES.cumsum()[np.subtract(TIMES, 1), None]*slow*s

    def force(a):
        return b + (coeff[:, 1]*(a @ Q)) @ Q.T*s

    blind = np.stack([b, drift, force(slow), force(s*g), inert[:, 0]*u*s+inert[:, 2]*w])
    if check:
        np.testing.assert_allclose(coeff, response.transfer(lam, 16, AGE, TIMES), rtol=2e-11, atol=2e-14)
        for j, op in enumerate((A, B, np.diag(A.diagonal()), A*signs*signs[:, None], np.zeros_like(A))):
            z = np.zeros_like(parts)
            velocity = parts
            for t, lr in enumerate(RATES, 1):
                velocity = .9*velocity+.1*(z @ op)
                z = (1-.001*lr)*z-lr*velocity/(1-.9**(AGE+t))
                if t in TIMES:
                    np.testing.assert_allclose(z*s, effects[j, TIMES.index(t)], rtol=2e-8, atol=1e-11)
    return dict(state=state, moments=moments, lam=lam, F=F, effects=effects, blind=blind)
