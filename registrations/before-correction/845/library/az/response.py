"""How a probability change at the output redirects updates to individual weights."""
import numpy as np
from scipy.linalg import eigh

from az import field


def jacobian(w, x):
    """Probabilities and derivatives of every logit, in flat parameter order."""
    h, p = field.states(w, x)
    d, n = len(w.Wi), len(w.Wo)
    back = np.broadcast_to(w.Wo, (len(x), n, d))
    v = np.empty((len(x), n, n, d))
    for j in reversed(range(n)):
        v[:, :, j] = back * (h[j+1][:, None] > 0)
        if j:
            back = v[:, :, j] @ w.Wh
    prev = np.ascontiguousarray(h[:-1].swapaxes(0, 1))
    recurrent = v.swapaxes(2, 3) @ prev[:, None]
    inputs = np.einsum('mkti,mt->mki', v, x)
    outputs = np.eye(n)[None, :, :, None]*h[-1][:, None, None]
    return p, np.concatenate([inputs, recurrent.reshape(len(x), n, -1), outputs.reshape(len(x), n, -1)], 2)


def curvature(w, x):
    """Generalized Gauss-Newton matrix and its analogue for uniform class probabilities."""
    H = K = 0.
    n = len(w.Wo)
    for i in range(0, len(x), 512):
        p, J = jacobian(w, x[i:i+512])
        J -= J.mean(1, keepdims=True)
        rows = J.reshape(-1, J.shape[2])
        K += rows.T @ rows
        J -= np.einsum('mn,mnd->md', p, J)[:, None]
        J *= np.sqrt(p)[:, :, None]
        H += rows.T @ rows
    return np.stack([H, K/n])/len(x)


def scale(v, age):
    """Square root of the diagonal multiplier used by Adam at the given age."""
    return (np.sqrt(v/(1-.999**age))+1e-8)**(-.5)


def modes(H, s):
    values, basis = eigh(H*s*s[:, None])
    return values[::-1], basis[:, ::-1]


def rates(d, age, stop):
    t = np.arange(age, age+stop)
    return .04/np.sqrt(d)*np.minimum(1., t/16384)*np.maximum(.01, .01**(2*t/2**20))


def transfer(values, d, age, stops):
    """Response of each eigenvector to initial momentum, a constant gradient and weight decay."""
    m, g, w = np.eye(3)[:, :, None]
    x = np.zeros((3, len(values)))
    out = []
    for j, rate in enumerate(rates(d, age, stops[-1]), 1):
        m = .9*m+.1*(g+values*x)
        x = x-rate*(m/(1-.9**(age+j))+.001*(w+x))
        if j in stops:
            out.append(x)
    return np.stack(out)
