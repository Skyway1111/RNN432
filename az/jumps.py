"""Gradient changes when a recurrent ReLU crosses zero."""
import numpy as np
from scipy.special import ndtr, softmax

from az import field


def boundaries(w, x, h, t):
    """Normal b, downstream derivative l and density at zero for every row and unit.

    h contains the initial state and all states before the varied input.
    b omits the readout coordinates, whose derivatives are all zero.
    """
    a, r, o = w
    n, d = len(o), len(a)
    j = np.tile(np.arange(d), len(x))
    i = np.repeat(np.arange(len(x)), d)
    ix = np.arange(len(i))
    bias = h[t] @ r.T
    root = (-bias/a).ravel()
    density = np.exp(-.5*root**2)/np.sqrt(2*np.pi)/abs(a[j])
    v = x[i].copy()
    v[:, t] = root
    z = bias[i]+root[:, None]*a
    z[ix, j] = 0.
    state = np.maximum(z, 0)
    gates = []
    for k in range(t+1, n):
        state = np.maximum(state @ r.T+v[:, k, None]*a, 0)
        gates.append(state > 0)
    err = softmax(state @ o.T, axis=1)
    err[ix, v.argsort(1, kind='stable')[:, -2]] -= 1
    back = err @ o
    for mask in reversed(gates):
        back = (back*mask) @ r

    adj = np.zeros((len(i), t+1, d))
    adj[ix, t, j] = 1
    for k in reversed(range(t)):
        adj[:, k] = (adj[:, k+1] @ r)*(h[k+1, i] > 0)
    inputs = np.einsum('mtd,mt->md', adj, v[:, :t+1])
    recurrent = adj.swapaxes(1, 2) @ h[:t+1, i].swapaxes(0, 1)
    return np.column_stack([inputs, recurrent.reshape(len(i), -1)]), back[ix, j], density


def surface(w, x, directions, scale, block=128):
    """Leading changes per time, displacement and neuron, for nonzero input weights.

    Columns integrate the flip count, l², |scale*b|², l²|scale*b|² and l²|b|².
    The first token gives no infinitesimal flips. Finite input sign reversals
    can flip every example there, as captured by conditional_counts.
    """
    n, d = len(w.Wo), len(w.Wi)
    if np.any(w.Wi == 0):
        raise ValueError("a zero input weight requires a different section")
    h = field.states(w, x)[0]
    size = d+d*d
    out = np.zeros((n, len(directions), d, 5))
    for t in range(1, n):
        for start in range(0, len(x), block):
            sl = slice(start, start+block)
            b, loss, density = boundaries(w, x[sl], h[:, sl], t)
            prob = abs(b @ directions[:, :size].T)*density[:, None]
            energy = np.sum((b*scale[:size])**2, 1)
            values = np.column_stack([np.ones(len(b)), loss**2, energy, energy*loss**2,
                                      np.sum(b*b, 1)*loss**2])
            out[t] += np.einsum('mik,mir->kir', prob.reshape(-1, d, len(directions)),
                                values.reshape(-1, d, 5))/len(x)
    return out


def conditional_counts(w, v, x):
    """Average probabilities of disagreement, integrating the current token at both endpoints."""
    def opening(a, bias):
        root = np.divide(bias, np.abs(a), out=np.zeros_like(bias), where=a != 0)
        return np.where(a == 0, bias > 0, ndtr(root))

    h = np.zeros((len(x), len(w.Wi)))
    k = h.copy()
    opposite = np.signbit(w.Wi) != np.signbit(v.Wi)
    counts = []
    for col in x.T:
        u, z = h @ w.Wh.T, k @ v.Wh.T
        p, q = opening(w.Wi, u), opening(v.Wi, z)
        counts.append(np.where(opposite, 1-abs(p+q-1), abs(p-q)).mean(0))
        h = np.maximum(u+col[:, None]*w.Wi, 0)
        k = np.maximum(z+col[:, None]*v.Wi, 0)
    return np.stack(counts)


def residuals(w, x, y):
    h, adj = field.states(w, x)
    adj[np.arange(len(x)), y] -= 1.
    return h, adj, h[1:] > 0


def gradient(w, x, h, adj, mask):
    """Mean gradient. Supply the derivative mask separately from the forward activations."""
    a, r, o = w
    back = adj @ o
    inputs, recurrent = np.zeros_like(a), np.zeros_like(r)
    for t in reversed(range(len(o))):
        back *= mask[t]
        inputs += x[:, t] @ back
        if t:
            recurrent += back.T @ h[t]
            back = back @ r
    return field.pack((inputs, recurrent, adj.T @ h[-1]))/len(x)


def correction(w, x, h, adj, mask, reference, multiplier=None):
    """Restore the mean gradient of the live network from one with inherited derivatives."""
    i = np.flatnonzero((mask != reference).any((0, 2)))
    if not len(i):
        return np.zeros(sum(a.size for a in w))
    data = (w, x[i], h[:, i], adj[i] if multiplier is None else adj[i]*multiplier[i, None])
    jump = gradient(*data, mask[:, i])-gradient(*data, reference[:, i])
    return jump*(len(i)/len(x))


def rows(w, x, h, adj, mask):
    """Per-example gradients in the model's flat parameter order."""
    back = field.backward(w, h, adj, mask)
    inputs = np.einsum('mti,mt->mi', back, x)
    recurrent = back.swapaxes(1, 2) @ h[:-1].swapaxes(0, 1)
    outputs = adj[:, :, None]*h[-1, :, None]
    return np.column_stack([inputs, recurrent.reshape(len(x), -1), outputs.reshape(len(x), -1)])
