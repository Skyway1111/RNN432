"""Forecast a single intervention from a clean online stream without access to E."""
import numpy as np
import torch

from az import field, jumps
from core import AGE, BATCH, D, DIM, N, STEPS, STOP, batch, network, residuals, seed, train, update
from follow import decisions
from run import get

METHODS = ('tangent', 'meanH', 'moment')


def shifts(w, x, h, f, delta):
    """Linearized preactivations and hidden states, with only clean masks."""
    a, r, _ = w
    da = delta[:, :D]
    dr = delta[:, D:D+D*D].reshape(-1, D, D)
    dh = np.zeros((len(delta), *h.shape))
    sites = np.full((len(delta), 4), -1, dtype=int)
    for j in range(N):
        value = h[j] @ r.T+x[:, j, None]*a
        du = dh[:, j] @ r.T+h[j] @ dr.transpose(0, 2, 1)+x[None, :, j, None]*da[:, None]
        changed = (value+du > 0) != f[j]
        for k in np.flatnonzero((sites[:, 0]<0) & changed.any((1, 2))):
            i, u = np.unravel_index(changed[k].argmax(), changed[k].shape)
            sites[k] = j, i, u, 1-2*int(f[j, i, u])
        dh[:, j+1] = du*f[j]
    return sites, dh


def hessian_vector(w, x, y, data, dw, dh):
    h, error, f = data
    a, r, o = w
    _, dr, do = network(dw)
    p = error.copy()
    p[np.arange(BATCH), y] += 1.
    dz = dh[-1] @ o.T+h[-1] @ do.T
    dp = p*(dz-(p*dz).sum(1, keepdims=True))
    back, change = error @ o, dp @ o+error @ do
    wi, wh = np.zeros_like(a), np.zeros_like(r)
    for j in range(N-1, -1, -1):
        back *= f[j]
        change *= f[j]
        wi += x[:, j] @ change
        if j:
            wh += change.T @ h[j]+back.T @ dh[j]
            change = change @ r+back @ dr
            back = back @ r
    return field.pack((wi, wh, dp.T @ h[-1]+error.T @ dh[-1]))/BATCH


def update_delta(delta, post, g, dg, t):
    eta = STEPS[t-1]
    dw, dm, dv = delta
    dm = .9*dm+.1*dg
    dv = .999*dv+.002*g*dg
    rms = np.sqrt(post[2]/(1-.999**(AGE+t)))
    mult = 1/(rms+1.e-8)
    change = dm-.5*post[1]*mult*rms*dv/post[2]
    dw = (1-.001*eta)*dw-eta*mult*change/(1-.9**(AGE+t))
    return np.stack([dw, dm, dv])


def check_step(A, x, y, t, delta, dg, next_delta):
    """Independent second derivatives and optimizer JVP by Torch autodiff."""
    from verify import forward
    w = torch.tensor(A[0])
    X, Y = torch.from_numpy(x), torch.from_numpy(y)
    fn = lambda z: torch.nn.functional.cross_entropy(forward(z, X)[0], Y)
    _, prod = torch.autograd.functional.hvp(fn, w, torch.tensor(delta[0]))
    np.testing.assert_allclose(prod.numpy(), dg, rtol=1.e-8, atol=1.e-15)

    def advance(state):
        w, m, v = state
        grad, = torch.autograd.grad(fn(w), w, create_graph=True)
        m = .9*m+.1*grad
        v = .999*v+.001*grad.square()
        eta = float(STEPS[t-1])
        w = (1-.001*eta)*w-(eta/(1-.9**(AGE+t)))*m/((v/(1-.999**(AGE+t))).sqrt()+1e-8)
        return torch.stack([w, m, v])
    _, expected = torch.autograd.functional.jvp(advance, torch.tensor(A), torch.tensor(delta))
    np.testing.assert_allclose(expected.numpy(), next_delta, rtol=1.e-8, atol=1.e-15)


def predict(i, stream, bank, check=False):
    A, s = bank['state'], bank['s']
    rng = np.random.default_rng(seed(i, 2+stream))
    delta = np.zeros_like(A)
    delta[1] = -A[1]/4096.
    metric, zero = s*bank['H']*s[:, None], np.zeros_like(s)
    z = np.zeros((2, DIM))
    u = np.tile(s*delta[1], (2,1))
    when = np.full(3, STOP+1)
    sites = np.full((3, 4), -1)
    kicks = np.zeros((3, DIM))
    shots = np.zeros((3, *A.shape))
    checked = 0
    for t in range(1, STOP+1):
        x, y = batch(rng, np.float64)
        if np.all(when <= STOP):
            A, _ = train(A, x, y, t)
            continue
        w = network(A[0])
        h, p, f = data = residuals(w, x, y)
        g = jumps.gradient(w, x, *data)
        after = update(A, g, t)
        live = np.flatnonzero(when > STOP)
        dw = np.vstack([delta[0], z*s])[live]
        which, dh = shifts(w, x, h, f, dw)
        for a, key in zip(live, which):
            if key[0] >= 0:
                when[a], sites[a] = t, key
                mask = f.copy()
                mask[tuple(key[:3])] ^= True
                bit = jumps.gradient(w, x, h, p, mask)
                kicks[a] = bit-g
                shots[a] = update(A, bit, t)
        if when[0] > STOP:
            dg = hessian_vector(w, x, y, data, delta[0], dh[0])
            adv = update_delta(delta, after, g, dg, t)
            if check and t in (1, 2, 4, 16):
                check_step(A, x, y, t, delta, dg, adv)
                checked += 1
            delta = adv
        eta = STEPS[t-1]
        u = .9*u+.1*np.stack((metric @ z[0], zero))
        z = (1.-.001*eta)*z-eta*u/(1.-.9**(AGE+t))
        A = after
    return dict(when=when, sites=sites, kicks=kicks, shots=shots, end=A[0], checks=checked)


def execute(i, stream, prediction):
    # Evaluate every prediction at a common absolute age. Reuse identical edits.
    e = get('event', i, stream)
    z = get('path', i, stream)
    np.testing.assert_array_equal(prediction['end'], z['fixed'][0])
    when = [*prediction['when'], int(e['t'])]
    sites = [v[:3] for v in prediction['sites']]
    shots = list(prediction['shots'])
    if when[-1] <= STOP:
        sites.append(e['flips'][0])
        shots.append(update(e['before'][0], e['bit'], when[-1]))
    else:
        sites.append(np.full(3, -1))
        shots.append(np.zeros((3,DIM)))
    rng = np.random.default_rng(seed(i, 2+stream))
    unique = {}
    for t, site, shot in zip(when, sites, shots):
        key = (t, *site)
        if key in unique:
            np.testing.assert_array_equal(shot, unique[key])
        unique[key] = shot
    for k in range(1, STOP+1):
        if k <= min(when):
            rng.standard_normal((BATCH, N))
            continue
        x, y = batch(rng, np.float64)
        for key, state in unique.items():
            if key[0] < k:
                unique[key] = train(state, x, y, k)[0]
    end = np.stack([unique[t,*site][0] if t <= STOP else prediction['end'] for t, site in zip(when, sites)])
    wd = np.concatenate((z['fixed'][:3], end))
    result = decisions(i, [wd])[0]
    np.testing.assert_array_equal(result[:3, :6], z['fixed_choices'][:3, :6])
    return dict(w=end, scores=result, unique=len(unique))
