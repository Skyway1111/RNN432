"""Independent sampling, dense recurrence, forecasts and squared contrasts for #2121."""
from itertools import combinations, product

import numpy as np
from scipy.special import ndtri

TRIPLES = np.array([(j, k, i) for k in range(2, 10) for j in range(k) for i in range(k) if i != j])
OTHERS = np.array([sorted(set(range(10))-set(row)) for row in TRIPLES])
PAIRS = [np.array([(u, v) for u, v in combinations(range(8), 2)
                   if (u ^ v).bit_length() == level]).T for level in (1, 2, 3)]


def draw(rng, n):
    f = rng.beta(7, 4, size=(n, 1))
    q = rng.dirichlet(np.ones(3), size=n)
    lo = np.column_stack([f, f+(1-f)*q[:, :1], 1-(1-f)*q[:, 2:]])
    x = ndtri(lo[:, :, None]+((1-f)*q)[:, :, None]*rng.uniform(size=(n, 3, 2)))
    low = ndtri(f*np.column_stack((np.ones(n), rng.uniform(size=(n, 6)))))
    idx = rng.integers(0, len(TRIPLES), size=2*n)
    y, rest = TRIPLES[idx], OTHERS[idx]
    h = np.zeros((2*n, 2, 2, 10))
    for s in (0, 1):
        b = rng.permuted(low.repeat(2, axis=0), axis=1)
        c = b.copy()
        for k in range(4, 10):
            at = y[:, 1] == k
            c[at, :k-2] = rng.permuted(b[at, :k-2], axis=1)
        for t, row in enumerate([b, c]):
            np.put_along_axis(h[:, s, t], rest, row, axis=1)
            np.put_along_axis(h[:, s, t], y[:, [0, 2]], ndtri(lo[:, 1:]).repeat(2, axis=0), axis=1)
    return h, y, x, q


def contrasts(f, q):
    n = len(q)
    f = f.reshape(n, 8, 3, 2).astype(float)
    m = np.einsum("nc,njcr->njr", q, f)
    p = m.mean(axis=(1, 2))
    D = (m*(1-m[..., ::-1])).mean(axis=(1, 2))
    def weigh(a):
        return (a.mean(1)*q).sum(1)
    W = weigh((f[..., 0] != f[..., 1]))/2
    wband = (f[..., 0] != f[..., 1]).mean(1)*q/2
    jband = wband*q
    frozen = []
    for ix in product((0, 1), repeat=3):
        z = f[:, :, np.arange(3), ix]
        u = np.einsum("nb,njb->nj", q, z)
        frozen.append(u*(1-u))
    frozen = np.stack(frozen)
    paired = (frozen[:4]+frozen[7:3:-1])/2
    limits = [v.mean(axis=1) for v in [paired.mean(0), paired.min(0), paired.max(0)]]
    i, b, outer, j = [], [], [], []
    for left, right in PAIRS:
        df = f[:, left]-f[:, right]
        dm = m[:, left]-m[:, right]
        i.append(weigh((df[..., 0]-df[..., 1])**2)/4)
        j.append(weigh((df[..., 0]-df[..., 1])**2*q[:, None])/4)
        outer.append((dm[..., 0]*dm[..., 1]).mean(1)/2)
        b.append(weigh(df[..., 0]*df[..., 1])/2-outer[-1])
    return np.column_stack([p, p*p, D, W, *i, *b, *outer, jband.sum(1), *limits, *j, wband, jband])


def independent(w, case, forecast):
    a, r, o = w
    hist, y, x, q = case
    n = len(q)
    seq = np.broadcast_to(hist[..., None, None, :], (2*n, 2, 2, 3, 2, 10)).copy()
    seq[np.arange(2*n), :, :, :, :, y[:, 1]] = x.repeat(2, axis=0)[:, None, None]
    target = (seq.argsort(axis=-1)[..., -2] if forecast else y[:, None, None, :, None])
    h = np.zeros((len(seq)*24, 16))
    gate = np.zeros((2*n, 2, 2, 3, 16))
    local = np.zeros_like(gate)
    for t, xt in enumerate(seq.reshape(-1, 10).T):
        u = h @ r.T + np.outer(xt, a)
        h = np.clip(u, 0, None)
        if forecast and t >= 4:
            # Push the target's initial change directly through donor secants.
            arrive, suffix = y[:, 1] == t, (y[:, 1] >= 4) & (y[:, 1] < t)
            values = h.reshape(2*n, 2, 2, 3, 2, 16)
            diff = values[..., 1, :] - values[..., 0, :]
            gate[arrive] = local[arrive] = diff[arrive]
            if suffix.any():
                p0, p1 = np.moveaxis(u.reshape(values.shape)[suffix], -2, 0)
                delta = p1-p0
                slopes = np.divide(diff[suffix], delta, out=np.heaviside(p0, 0), where=delta != 0)
                gate[suffix] = (gate[suffix] @ r.T)*np.flip(slopes, axis=2)
                local[suffix] = (local[suffix] @ r.T)*(p0 > 0)
    z = (h @ o.T).reshape(2*n, 2, 2, 3, 2, 10)
    f = z.argmax(-1) != target
    terms = contrasts(f, q)
    if not forecast:
        return np.pad(terms, ((0, 0), (0, 11)))
    anchor, dest = np.moveaxis(z, -2, 0)
    add = anchor + np.flip(dest-anchor, axis=2)
    shifted = anchor + gate @ o.T
    exact = y[:, 1] == 9
    np.testing.assert_allclose(shifted[exact], dest[exact], atol=1e-10, rtol=1e-12)
    np.testing.assert_array_equal(shifted[exact].argmax(-1), dest[exact].argmax(-1))
    valid = ((y[:, 1] >= 4) & (y[:, 1] <= 8)).reshape(n, 2, 1)
    def total(event):
        return (event.reshape(n, 2, 4, 3).mean(axis=2)*valid*q[:, None]).sum(axis=(1, 2))/2
    flip = f[..., 1] ^ f[..., 0]
    extra = [total(flip)]
    for method in (add, shifted, 2*add-shifted, anchor+local @ o.T, np.flip(dest, axis=2)):
        pred = (method.argmax(-1) != target[..., 1]) ^ f[..., 0]
        extra.extend((total(pred), total(pred & flip)))
    return np.column_stack((terms, *extra))
