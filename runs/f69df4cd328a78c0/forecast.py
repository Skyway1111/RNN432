"""Center-only rule. A competitor is nominated by input rank, never by model output."""
import numpy as np

STEP = 4096


def ranks(x):
    r, q, p = x.argsort(1)[:, -3:].T
    return p, q, r


def center(w, x, q):
    """Preactivation and its derivative along x_q with the center's masks."""
    z, v = np.empty((2, len(x), 10, 16))
    state = slope = np.zeros((len(x), 16))
    for t, u in enumerate(x.T):
        z[:, t] = state @ w.Wh.T + u[:, None] * w.Wi
        v[:, t] = slope @ w.Wh.T + (q == t)[:, None] * w.Wi
        state = np.maximum(z[:, t], 0)
        slope = v[:, t] * (z[:, t] > 0)
    return z, v, state, slope


def backward(w, z, contrast):
    g = np.empty_like(z)
    g[:, 9] = contrast
    for t in range(9, 0, -1):
        g[:, t-1] = (g[:, t]*(z[:, t] > 0)) @ w.Wh
    return g


def nominate(w, x, p, q, r):
    """The leading positive signed hinge, shared by repair and line estimator."""
    n = np.arange(len(x))
    slot = np.arange(10)
    h = np.where((slot < p[:, None]) & (slot != q[:, None]), x, -np.inf).argmax(1)
    assert np.all((q < p) & (p >= 2) & (h != q) & (h < p))
    d = .75*np.minimum(x[n, p] - x[n, q], x[n, q] - x[n, r])
    assert (d > 0).all()
    z, v, state, slope = center(w, x, q)
    contrast = w.Wo[q]-w.Wo[h]
    g = backward(w, z, contrast)
    u = .5*np.maximum(d[:, None, None]*np.abs(v)-np.abs(z), 0)
    c = u*g
    best = c.reshape(-1, 160).argmax(1)
    on = c.reshape(-1, 160)[n, best] > 0
    return h, d, z, v, state, slope, contrast, g, u, c, best, on


def forecast(w, x, p, q, r):
    h, d, z, v, state, slope, contrast, g, u, c, best, on = nominate(w, x, p, q, r)
    n = np.arange(len(x))
    dot = lambda a: np.einsum('ij,ij->i', a, contrast)
    # A hinge corrects the extrapolation only on its far side.
    plus = z*v < 0
    j = c.sum((1, 2))
    dp = d*dot(slope) + 2*(c*plus).sum((1, 2))
    dm = 2*j-dp
    lift = np.minimum(dm, dp)
    free = (lift > 0) & on
    folded = np.abs(dot(state))
    warn = free & (lift > folded)
    radius = np.divide(np.abs(z), np.abs(v), out=np.full_like(z, np.inf), where=v != 0)
    near = radius.reshape(-1, 160).argmin(1)
    local = u.reshape(-1, 160).argmax(1)
    scaled = (u*w.Wo.std(0)).reshape(-1, 160).argmax(1)
    t = best//16
    effect = g[n, t].copy()
    effect[n, best % 16] = -np.inf
    leverage = effect.argmax(1) + 16*t
    pre = np.where((np.arange(10) < p[:, None])[:, :, None], c, 0)
    early = pre.reshape(-1, 160).argmax(1)
    at = 16*p + c[n, p].argmax(1)
    site = np.stack([best, near, local, scaled, early, at, leverage], axis=1)
    dose = u.reshape(-1, 160)[n[:, None], site]
    dose[:, 0] *= on
    dose[:, 4:6] *= c.reshape(-1, 160)[n[:, None], site[:, 4:6]] > 0
    dose[:, 6] = dose[:, 0]
    return dict(h=h, d=d, j=j, lift=lift, free=free, warn=warn, folded=folded,
                radius=radius.reshape(-1, 160)[n, near], site=site, dose=dose, on=on,
                near_c=c.reshape(-1, 160)[n, near], peak=c.reshape(-1, 160)[n, best])


def batched(w, x, p, q, r):
    pieces = [forecast(w, *(a[i:i+STEP] for a in (x, p, q, r))) for i in range(0, len(x), STEP)]
    return {k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
