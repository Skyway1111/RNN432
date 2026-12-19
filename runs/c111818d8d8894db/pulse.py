"""Paired gradient shocks. Run from the repository root with PYTHONPATH=."""
from hashlib import sha256
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
import torch

from az import field, response, zoo

assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'.cache'
CACHE.mkdir(exist_ok=True)
D, N, B, T = 16, 10, 1024, 32
AGES = (2048, 4096)
WIDTH = D*(1+D+N)
REC = slice(D, D*(D+1))


def seed(i, stream):
    return 1917000+100*stream-i-1 if i < 0 else 1900000+1000*stream+i


def batch(rng):
    x = torch.randn(B, N, generator=rng)
    return x, x.sort(dim=1, stable=True).indices[:, -2]


def data(i, stream, steps):
    rng = torch.Generator().manual_seed(seed(i, stream))
    return [batch(rng) for _ in range(steps)]


def prefixes(i):
    state = zoo.training(zoo.initialize(seed(i, 0)))
    rng = torch.Generator().manual_seed(seed(i, 1))
    for t in range(1, max(AGES)+1):
        zoo.update(state, *batch(rng))
        if t in AGES:
            yield t, state


@torch.no_grad()
def restore(root, age, multiplier=1.):
    net, opt, clock = zoo.training(zoo.initialize(1919999))  # overwrite all parameters
    clock.last_epoch = age
    clock.base_lrs[0] *= multiplier
    opt.param_groups[0]['lr'] = clock.base_lrs[0]*clock.lr_lambdas[0](age)
    for p, vals in zip(net.parameters(), torch.tensor(root, dtype=torch.float32).split((16,256,160), 1)):
        w, m, v = vals.reshape(3, *p.shape)
        p.copy_(w)
        opt.state[p] = dict(step=torch.tensor(float(age)), exp_avg=m.clone(), exp_avg_sq=v.clone())
    return net, opt, clock


def backward(net, x, y):
    net.zero_grad(set_to_none=True)
    z = net[1](net[0](x[..., None])[1][0])
    torch.nn.functional.cross_entropy(z, y).backward()


def frozen(net, rows):
    g = []
    for x, y in rows:
        backward(net, x, y)
        g.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
    return torch.stack(g).double().numpy()


def panel(i, stream, order):
    return ndtri(qmc.Sobol(N, scramble=True, seed=seed(-1, stream) if i < 0 else 1906000+stream).random_base2(order))


def projected_noise(model, x, direction):
    """Projected gradient noise, via one parameter JVP and the hard-label residual."""
    wi, R, O = model
    a, r, o = field.unpack(direction, D, N)
    h, p = field.states(model, x)
    dh = np.zeros_like(h[0])
    for j, z in enumerate(x.T):
        dh = (dh@R.T + h[j]@r.T + z[:, None]*a)*(h[j+1] > 0)
    dz = dh@O.T+h[-1]@o.T
    y = x.argsort(1)[:, -2]
    g = (p*dz).sum(1)-dz[np.arange(len(x)), y]
    return g.mean(), g.var()/B


def kernel(lam, age, rate=1.):
    """Adjoint recursion. Return all T coefficients from direct gradient to final position."""
    x, m = np.ones_like(lam), np.zeros_like(lam)
    h = []
    for j, eta in reversed(list(enumerate(rate*response.rates(D, age, T), 1))):
        m = m-eta*x/(1-.9**(age+j))
        h.append(.1*m)
        x = (1-.001*eta)*x+.1*lam*m
        m = .9*m
    return np.array(h[::-1])


def path(lam, force, age, rate=1.):
    """Columns are time. Last axis can also index independent modes."""
    m = z = 0.
    out = []
    for j, eta in enumerate(rate*response.rates(D, age, len(force)), 1):
        m = .9*m+.1*(lam*z+force[j-1])
        z = (1.-eta*.001)*z-eta*m/(1-.9**(age+j))
        out.append(z)
    return np.array(out)


def geometry(i, age, state):
    root = zoo.snapshot(state)
    w, _, v = root
    s = response.scale(v, age)
    model = field.unpack(w, D, N)
    H, K = response.curvature(model, panel(i, 6, 13))
    val, V = response.modes(H, s)
    if V[np.argmax(abs(V[:,0])), 0] < 0:
        V[:,0] *= -1
    q = V[:,0]
    K *= val.sum()/((s*s)@K.diagonal())
    kval, U = response.modes(K, s)
    g, C = projected_noise(model, panel(i, 7, 15), s*q)
    sham = np.random.default_rng(seed(i, 4)).choice([-1., 1.], size=(128, WIDTH))*q
    sham = sham[np.argmin(abs(sham@q))]
    return dict(root=root, s=s, val=val, V=V, kval=kval, U=U, C=C, g=g, sham=sham,
                G=frozen(state[0], data(i, 2, T))*s, G2=frozen(state[0], data(i, 3, T))*s)


def waves(h):
    """Each pair of columns spans one real Fourier plane, RMS one per unit direction."""
    t = np.arange(T)
    theta = (2*np.pi/T)*np.arange(1,T//2)[:,None]*t
    planes = np.sqrt(2)*np.stack([np.cos(theta), np.sin(theta)], -1)
    coef = h@planes
    radii = np.linalg.norm(coef, axis=1)
    phase = coef/radii[:, None]
    peak = (planes*phase[:, None]).sum(-1)
    null = (planes*(phase[:, ::-1]*[-1,1])[:, None]).sum(-1)
    return np.argmax(radii)+1, peak, null, radii


def digest(bank):
    h = sha256()
    for k, v in sorted(bank.items()):
        a = np.asarray(v)
        assert np.isfinite(a).all(), k
        h.update(k.encode())
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def read(phase, i, age):
    with np.load(CACHE/f'{phase}_{i}_{age}.npz') as fp:
        return dict(fp)


def save(phase, i, age, bank):
    digest(bank)
    np.savez(CACHE/f'{phase}_{i}_{age}.npz', **bank)


def pilot(i):
    t = time.process_time()
    for age, state in prefixes(i):
        print(i, age, 'prefix', time.process_time()-t)
        t = time.process_time()
        bank = geometry(i, age, state)
        save('pilot', i, age, bank)
        a = bank['val'][0]*response.rates(D,age,1)[0]
        k1, k2 = [waves(kernel(bank['val'][0], age, rate))[0] for rate in (1.,.5)]
        print('geometry', time.process_time()-t, 'a', a, 'k', k1, k2,
              'C/F', bank['C']*B/bank['val'][0], 'kappa', bank['kval'][0]/bank['val'][0])
        t = time.process_time()
