"""Stop on the first mismatched mask. Forecast and construct edits before continuing."""
import numpy as np

from az import jumps
from core import (BATCH, D, DIM, N, STEPS, STOP, SUB, batch, hazard, network,
                  pulse_paths, residuals, seed, update)

# I, sign scramble, opposite, reduced, increased, other unit, other token, other
# row at same gate, matched high/low, flip only receiver or only other weights.
INJECT = 'ISOdbGKCHLPQhl'
ARMS = 'AERF'+INJECT+'DJYMBW'
SINGLE = 'AERFIS'
HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)


def normals(w, x, data, t, rows, units):
    """Exact b and l on selected gates at a common token."""
    h, adj, f = data
    back = adj[rows] @ w.Wo
    for k in range(N-1, t, -1):
        back = (back*f[k, rows]) @ w.Wh
    g = np.zeros((len(rows), t+1, D))
    g[np.arange(len(rows)), t, units] = 1.
    for k in range(t-1, -1, -1):
        g[:, k] = (g[:, k+1] @ w.Wh)*f[k, rows]
    inputs = np.einsum('mti,mt->mi', g, x[rows, :t+1])
    recurrent = g.swapaxes(1, 2) @ h[:t+1, rows].swapaxes(0, 1)
    b = np.zeros((len(rows), DIM))
    b[:, :D] = inputs
    b[:, D:SUB] = recurrent.reshape(len(rows), -1)
    return b, back[np.arange(len(rows)), units]


def predict_jump(w, x, data, flips):
    # Evaluate the local jump at the exact root using the A weights.
    out = np.zeros(DIM)
    main = np.zeros_like(out)
    f = data[2]
    for t in np.unique(flips[:, 0]):
        rows, units = flips[flips[:, 0] == t, 1:].T
        u = x[rows].copy()
        root = -np.sum(data[0][t, rows]*w.Wh[units], 1)/w.Wi[units]
        u[:, t] = root
        z = residuals(w, u, u.argsort(1, kind='stable')[:, -2])
        b, loss = normals(w, u, z, t, np.arange(len(u)), units)
        factor = (1.-2.*f[t, rows, units])*loss/BATCH
        out += factor @ b
        # Direct terms of b, dropping all prior uses of shared weights.
        np.add.at(main, units, factor*root)
        np.add.at(main[D:SUB].reshape(D, D), units, factor[:, None]*data[0][t, rows])
    return out, main


def normalize(g, s):
    norm = np.linalg.norm(g*s, axis=-1, keepdims=True)
    return g/np.maximum(norm, 1e-80)


def pair(pool, units, s, H, t, q):
    # Match same token, distinct receivers, scaled length exactly. Select within
    # tight calipers on weight, gradient, and output before maximizing hazard.
    path = pulse_paths(pool, s, H, t, 7)
    score = hazard(q, path).sum(0)
    step = pool*s**2
    feat = np.column_stack([np.linalg.norm(pool, axis=1), np.linalg.norm(step, axis=1),
                            np.sqrt(np.maximum((step*(step @ H)).sum(1), 1.e-40))])
    delta = abs(np.log(feat[:, None]/feat[None, :])).max(2)
    different = units[:, None] != units
    slack = max(.075, delta[different].min()+1.e-10)
    ratio = score[:, None]/np.maximum(1.e-80, score[None, :])
    rank = np.where(different & (delta <= slack), ratio, -np.inf)
    a, b = np.unravel_index(rank.argmax(), rank.shape)
    return a, b, np.r_[score[a], score[b], feat[a], feat[b], delta[a, b], slack]


def controls(w, x, data, site, t, j, rng, bank):
    token, row, unit = site
    s = bank['s']
    h, _, f = data
    z = h[token] @ w.Wh.T+x[:, token, None]*w.Wi
    # Nearest 16 other examples to each zero, same token as the first flip.
    z[row] = np.inf
    nearest = np.argsort(abs(z), axis=0, kind='stable')[:16]
    others = np.delete(np.arange(D), unit)
    rows = nearest[:, others].ravel()
    units = np.tile(others, len(nearest))

    def gate(k, a, b):
        n, loss = normals(w, x, data, k, a, b)
        orientation = (1.-2.*f[k, a, b])*np.where(loss < 0, -1., 1.)
        return normalize(n, s)*orientation[:, None], loss

    pool, loss = gate(token, rows, units)
    a, b, summary = pair(pool, units, s, bank['H'], t, bank['q'])
    S = j*(2*rng.integers(2, size=len(j))-1)
    other = rng.choice(others)
    lag = rng.choice(np.delete(np.arange(N), token))
    alt = nearest[0, unit]
    G = gate(token, [row], [other])[0][0]
    K = gate(lag, [row], [unit])[0][0]
    C = gate(token, [alt], [unit])[0][0]
    jnorm = np.linalg.norm(j*s)
    mask = np.ones(DIM)
    mask[unit] = -1
    mask[D+D*unit:D+D*(unit+1)] = -1
    # For two exponential survival curves, this common dose maximizes the gap at +8.
    high, low = summary[:2]
    dose = np.log(high/low)/(high-low) if high > low > 0 else 1/max(low, 1.)
    inj = np.stack([j, S, -j, j/16, j*16, G*jnorm, K*jnorm, C*jnorm,
                    pool[a]*jnorm, pool[b]*jnorm, j*mask, -j*mask, pool[a]*dose, pool[b]*dose])
    ratios = np.full(len(inj), jnorm)
    ratios[3:5] *= [1/16, 16]
    ratios[-2:] = dose
    np.testing.assert_allclose(np.linalg.norm(inj*s, axis=1), ratios, atol=1.e-15)
    loc = np.r_[other, lag, alt, rows[a], units[a], rows[b], units[b]]
    return inj, loc, np.r_[summary, abs(z[rows[[a, b]], units[[a, b]]]), loss[[a, b]]]


def predictions(bank, t, jhat, direct, inj):
    s, H, c = bank['s'], bank['H'], bank['c']
    paths = pulse_paths(inj, s, H, t, STOP-1)
    # Pulse itself is h=0. A mask disagreement at h=1 sees this first displacement.
    rates = hazard(c, paths)
    risk = -np.expm1(-rates.cumsum(0))
    full = pulse_paths(np.stack([jhat, direct]), s, H, t, 16)
    w = full[:, 0]*s
    inertia = -.1*(np.cumsum(STEPS[t-1:t+16]*.9**np.arange(17)))[:, None]*jhat*s**2
    fore = np.stack((w, inertia, full[:, 1]*s, paths[:17, 1]*s))
    return dict(prisk=risk[np.array(HORIZONS)-1], immediate=rates[0],
                pred=fore[:, [4, 16]], zlen=np.linalg.norm(paths[0], axis=1))


def detect(i, stream, bank, single=False):
    dtype = np.float32 if single else np.float64
    A = bank['state'].astype(dtype)
    E = A.copy()
    E[1] *= 1.-1/4096
    rng = np.random.default_rng(seed(i, 2+stream))
    ties = 0
    for t in range(1, STOP+1):
        x, y = batch(rng, dtype)
        ties += np.count_nonzero((x == x[np.arange(BATCH), y, None]).sum(1) > 1)
        w, v = network(A[0]), network(E[0])
        a, e = residuals(w, x, y), residuals(v, x, y)
        ga, ge = jumps.gradient(w, x, *a), jumps.gradient(v, x, *e)
        if np.array_equal(a[2], e[2]):
            A, E = update(A, ga, t), update(E, ge, t)
            continue
        gr = jumps.gradient(v, x, e[0], e[1], a[2])
        j = ge-gr
        flips = np.argwhere(a[2] != e[2])
        site = flips[0]
        data = dict(t=t, before=np.stack([A, E]), grad=np.stack([ga, ge, gr]), flips=flips,
                    j=j, ties=ties)
        ctrl = np.random.default_rng(seed(i, 4+stream))
        if single:
            S = (j*(2*ctrl.integers(2, size=len(j))-1)).astype(dtype)
            return dict(**data, inj=np.stack([j, S]))
        jhat, direct = predict_jump(w, x, a, flips)
        inj, loc, pairinfo = controls(w, x, a, site, t, j, ctrl, bank)
        # Communicate just one mask address to A. No E gradients or moments.
        token, row, unit = site
        toggle = a[2].copy()
        toggle[token, row, unit] ^= True
        bit = jumps.gradient(w, x, a[0], a[1], toggle)
        incoming = np.zeros_like(ga)
        incoming[unit] = x[row, token]
        incoming[D:SUB].reshape(D, D)[unit] = a[0][token, row]
        loss = normals(w, x, a, token, [row], [unit])[1][0]
        incoming *= (1.-2.*a[2][token, row, unit])*np.sign(loss or 1.)
        local = normalize(incoming, bank['s'])*np.linalg.norm(j*bank['s'])
        return dict(**data, jhat=jhat, direct=direct, inj=inj, loc=loc, pair=pairinfo, bit=bit, local=local,
                    **predictions(bank, t, jhat, direct, inj))
    return dict(t=STOP+1, before=np.stack([A, E]), ties=ties)
