"""How a probability change at the output redirects updates to individual weights."""
import numpy as np
from scipy.linalg import eigh

from az import field, jumps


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
    def gram(J):
        rows = J.reshape(-1, J.shape[2])
        return rows.T @ rows

    H = K = 0.
    n = len(w.Wo)
    for i in range(0, len(x), 512):
        p, J = jacobian(w, x[i:i+512])
        J -= J.mean(1, keepdims=True)
        K += gram(J)
        J -= np.einsum('mn,mnd->md', p, J)[:, None]
        J *= np.sqrt(p)[:, :, None]
        H += gram(J)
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


def gradients(w, x, adjoints, batch=2048):
    """Mean Jᵀa for several teaching signals with common forward states."""
    a, r, o = w
    m, nsignals, n = adjoints.shape
    d = len(a)
    paths = np.zeros((nsignals, n, d, d+1))
    outputs = np.zeros((nsignals, n, d))
    for j in range(0, m, batch):
        z = x[j:j+batch]
        y = adjoints[j:j+batch].transpose(1, 0, 2).copy()
        h = [np.zeros((len(z), d))]
        for t in z.T:
            h.append(np.maximum(h[-1] @ r.T+t[:, None]*a, 0))
        outputs += y.transpose(0, 2, 1) @ h[-1]
        back = y @ o
        for k in reversed(range(n)):
            back *= h[k+1] > 0
            paths[:, k] += back.transpose(0, 2, 1) @ np.column_stack([z[:, k], h[k]])
            if k:
                back = back @ r
    grad = (paths/m).sum(1)
    return np.concatenate([grad[..., 0], grad[..., 1:].reshape(nsignals, -1),
                           (outputs/m).reshape(nsignals, -1)], axis=1)


def propagate(values, schedule, age, displacement=0., moment=0.):
    """Linear response in the scaled eigenbasis after a disturbance at the given age."""
    x = np.broadcast_to(displacement, values.shape)
    m = np.broadcast_to(moment, values.shape)
    trajectory = [x]
    for j, rate in enumerate(schedule, 1):
        m = .9*m+.1*values*x
        x = (1-.001*rate)*x-rate*m/(1-.9**(age+j))
        trajectory.append(x)
    return np.stack(trajectory)


def pulse(values, schedule, age):
    """Position response to a unit gradient at the first step only."""
    x = m = np.zeros_like(values)
    out = []
    for j, rate in enumerate(schedule, 1):
        m = .9*m+.1*(values*x+(j == 1))
        x = x-rate*(m/(1-.9**(age+j))+.001*x)
        out.append(x)
    return np.stack(out)


def variance(values, schedule, age):
    """Position variance from independent unit-variance gradients at each update."""
    xx = xm = mm = 0.
    out = []
    for t, rate in enumerate(schedule, age+1):
        step, decay = rate/(1-.9**t), 1-.001*rate
        post = .81*mm+.01+.1*values*(.1*values*xx+1.8*xm)
        cross = .9*xm+.1*values*xx
        xx = decay**2*xx+step**2*post-2*step*decay*cross
        xm = decay*cross-step*post
        mm = post
        out.append(xx)
    return np.stack(out)


def stationary(a, noise):
    """Momentum variance, mean gradient variance and covariance for 0 < ηλ < 38."""
    u = noise/(19-.5*a)
    return u, 9.5*a*u, -.5*a*u


def pair_features(w, x):
    """Gap between the leading two logits, their indices and the gap gradient."""
    h = field.states(w, x)[0]
    logits = h[-1] @ w.Wo.T
    pair = (-logits).argsort(1, kind='stable')[:, :2]
    first, second = np.take_along_axis(logits, pair, axis=1).T
    unit = np.eye(len(w.Wo))
    adj = unit[pair[:, 0]]-unit[pair[:, 1]]
    return first-second, pair, jumps.rows(w, x, h, adj, h[1:] > 0)
