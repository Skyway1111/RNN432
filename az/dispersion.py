"""Local ReLU boundary measures and their effect on the covariance of Adam updates."""
import numpy as np
from scipy.special import erf

from az import field, jumps


def folded(mean, variance):
    """Expected absolute value of a normal variable, including the deterministic limit."""
    sd = np.sqrt(np.maximum(variance, 0))
    z = mean/sd.clip(min=1.e-30)
    return mean*erf(z/np.sqrt(2.))+sd*np.sqrt(2/np.pi)*np.exp(-z*z*.5)


def normals(w, x, scale, basis, seed, count=1536, block=128):
    """Systematic samples of boundary normals for counting crossings and weighting gradient jumps.

    Each draw has the same mass within its measure. Project only sampled rows
    into the scaled curvature basis. Readout coordinates of a normal are zero.
    """
    rng = np.random.default_rng(seed)
    if np.any(w.Wi == 0):
        raise ValueError("a zero input weight requires a different section")
    d = len(w.Wi)
    k = d*(d+1)
    h = field.states(w, x)[0]
    weights, vectors = [], []
    for t in range(1, len(w.Wo)):
        for j in range(0, len(x), block):
            sl = slice(j, j+block)
            b, loss, density = jumps.boundaries(w, x[sl], h[:, sl], t)
            a = b*scale[:k]
            length = np.linalg.norm(a, axis=1)
            mass = density*length/len(x)
            keep = mass > 0
            weights.append(np.stack([mass[keep], mass[keep]*(loss[keep]*length[keep])**2], 1))
            vectors.append(a[keep]/length[keep, None])

    total = np.cumsum(np.concatenate(weights), axis=0)
    offsets = np.cumsum([0, *map(len, vectors)])

    def draw(cdf):
        if not len(cdf) or not cdf[-1]:
            return 0., np.zeros((count, basis.shape[1]))
        ix = np.searchsorted(cdf, cdf[-1]*((np.arange(count)+rng.uniform())/count))
        start = np.searchsorted(ix, offsets)
        selected = [v[ix[i:j]-offset] for v, offset, i, j in zip(vectors, offsets, start, start[1:])]
        return cdf[-1]/count, np.concatenate(selected) @ basis[:k]

    return tuple(draw(cdf) for cdf in total.T)


def local(mean, measures, values):
    """Expected gate count and jump energy in the Adam and output metrics for one example."""
    (mc, C), (mj, J) = measures
    counts = np.abs(mean @ C.T)*mc
    energy = np.abs(mean @ J.T)*mj
    return np.stack([counts.sum(-1), energy.sum(-1), energy @ ((J**2) @ values)], axis=-1)


def propagate(values, schedule, age, measure, mean, batch=1024, rank=80, mode='full',
              factor=1., last=None, stops=()):
    """Propagate covariance around a known mean path, after the first update.

    Keep the leading modes for noise and all modes for the mean.
    At each step the jump size depends on how far the paths have separated.
    Return total and noise-only output energy, plus position covariance at requested stops.
    """
    if mode not in ('full', 'direct', 'diag'):
        raise ValueError(mode)
    mass, directions = measure
    q = directions[:, :rank]
    lam = values[:rank]
    offset = mean @ directions.T
    smooth = mean**2 @ values
    xx = xm = mm = np.zeros((len(lam), len(lam)))
    keep, path = [xx] if 1 in stops else [], [[smooth[0], 0.]]
    for i, rate in enumerate(schedule[1:], 2):
        u = offset[i-2]
        if last is not None and i > last:
            noise = 0.
        else:
            if mode == 'direct':
                size = np.abs(u)
            else:
                variance = np.einsum('ij,ij->i', q @ xx, q)
                size = folded(u, variance)
            weights = mass*factor/batch*size
            if mode == 'diag':
                noise = np.diag(weights @ (q**2))
            else:
                noise = q.T @ (weights[:, None]*q)

        # Update the three covariance blocks in momentum-then-position order.
        t = lam[:, None]*xm
        mm = .81*mm+.09*(t+t.T)+.01*(lam[:, None]*xx*lam+noise)
        mm = (mm+mm.T)*.5
        xm = .9*xm+.1*xx*lam
        decay, step = 1-.001*rate, rate/(1-.9**(age+i))
        xx = decay*decay*xx-decay*step*(xm+xm.T)+step**2*mm
        xx = (xx+xx.T)*.5
        xm = decay*xm-step*mm
        energy = xx.diagonal() @ lam
        path.append([smooth[i-1]+energy, energy])
        if i in stops:
            keep.append(xx)
    return np.stack(path), np.asarray(keep)
