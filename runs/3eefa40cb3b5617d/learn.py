"""Same supervised calibration batches and checkpoint rule for each learned edit."""
from dataclasses import dataclass
import numpy as np

from cases import Data, Net, Prefix, rng, strict

TRAIN = (64, 192, 48)
VALID = (1024, 4096, 1024)
STEPS = 256
MARKS = (64, 144, STEPS)
ARMS = ('P', 'constant', 'fraction', 'rank', 'phase', 'shuffle', 'single', 'readout', 'tied',
        'locked', 'MS', 'mean', 'iidR')
RATES = dict(single=.035, readout=.045, tied=.012, iidR=.012)
WEIGHTS = np.array([.20, .60, .20])


def rms(x):
    return np.maximum(np.sqrt(np.mean(x*x, axis=0)), 1e-10)


def design(x):
    """Linear whitening with a ridge. Last coordinate is the intercept."""
    d = x.shape[1]
    if d == 0:
        return np.ones((1, 1))
    m, s = x.mean(0), x.std(0)
    s = np.where(s > 1.e-10, s, 1.)
    f = (x-m)/s
    lam, v = np.linalg.eigh(f.T@f/len(f))
    w = (v/np.sqrt(.1+lam))@v.T/s[:, None]
    return np.block([[w, np.zeros((d, 1))], [(-m@w)[None], np.ones((1, 1))]])


def linear(x, mat):
    return x@mat[:-1]+mat[-1]


def loss_grad(scores, y, q, i, j, tau, lam=WEIGHTS, value=False):
    """Each group pays log(1+sum exp(non-target minus target)), pooled over four cells."""
    idx = np.arange(len(y)), y
    d = (scores-scores[idx][:, None])/tau
    d[idx] = -np.inf
    loss = 0.
    for arr, weight in zip((d[:4*q].reshape(q, -1), d[4*q:4*q+i], d[4*q+i:]), lam):
        high = np.maximum(0., arr.max(1, keepdims=True))
        arr -= high
        np.exp(arr, out=arr)
        denom = np.exp(-high)+arr.sum(1, keepdims=True)
        if value:
            loss += weight*np.mean(high+np.log(denom))
        arr *= (weight/len(arr)/tau)/denom
    d[idx] = -d.sum(1)
    return (loss, d) if value else d


def perf(z, y, counts):
    q, i, j = counts
    win = z[4*q:].argmax(1) == y[4*q:]
    return np.array([strict(z[:4*q], y[:4*q]).mean(), win[:i].mean(), win[i:].mean()])


def reshape_rows(x, counts, rows, steps):
    q, i, j = counts
    a = (4 if rows else 1)*q*steps
    b = a+i*steps
    return np.concatenate([v.reshape(steps, -1, *x.shape[1:]) for v in (x[:a], x[a:b], x[b:])], 1)


@dataclass
class Cal:
    data: Data
    p: Prefix
    x: np.ndarray
    z: np.ndarray
    h: np.ndarray
    y: np.ndarray

    @classmethod
    def draw(cls, net, seed, counts):
        data = Data(seed, counts, len(net.O))
        p = Prefix(net, data.p)
        z = data.inputs(p, net)
        return cls(data, p, data.full(), z, np.maximum(z, 0.), data.truth())


@dataclass
class Rule:
    arm: str
    beta: np.ndarray
    scale: np.ndarray
    step: int
    dose: float
    score: np.ndarray

    def shift(self, p, raw=False, net=None):
        coeff = linear(p.features('P' if self.arm == 'locked' else self.arm), self.beta)
        if self.arm == 'locked':
            scale = protected(p, net, coeff)
            return np.tanh(coeff)*scale*self.dose
        scale = self.scale if self.arm == 'constant' else p.box
        return np.tanh(coeff)*scale*(1. if raw else self.dose)

    def edited(self, net):
        b = self.beta*self.dose
        if self.arm == 'readout':
            return Net(net.a, net.R, net.O+b.T)
        assert self.arm in ('single', 'tied', 'iidR')
        return Net(net.a, net.R+b.T, net.O)

    def scores(self, net, cal):
        if self.arm == 'readout':
            return cal.h@self.edited(net).O.T
        if self.arm in ('tied', 'iidR'):
            edit = self.edited(net)
            return edit.feed(cal.x)@net.O.T
        if self.arm == 'single':
            u = cal.p.h[cal.data.owner, cal.data.order]@(self.dose*self.beta)
        else:
            u = self.shift(cal.p, net=net)[cal.data.owner]
        return np.maximum(0., cal.z+u)@net.O.T


def bptt(back, history, r):
    out = np.zeros_like(r)
    for j in range(len(history)-1, 1, -1):
        delta = back*(history[j] > 0)
        out += history[j-1].T@delta
        back = delta@r
    return out


def protected(p, net, coeff=None):
    lo, hi = p.interval(net)
    bounds = np.minimum(-lo, p.box), np.minimum(hi, p.box)
    return bounds if coeff is None else np.where(coeff >= 0., bounds[1], bounds[0])


class Learner:
    def __init__(self, net, seed, valid, sham, steps=STEPS, counts=TRAIN):
        self.net, self.steps, self.counts = net, steps, counts
        self.train = train = Cal.draw(net, seed, tuple(c*steps for c in counts))
        self.valid = v = Cal.draw(net, valid, VALID)
        self.base = perf(v.h@net.O.T, v.y, v.data.counts)
        q, i, j = counts
        self.owner = np.r_[np.arange(q).repeat(4), np.arange(q, q+i+j)]
        iid = slice(4*q*steps, (4*q+i)*steps)
        ordinary = train.h[iid]@net.O.T
        top = np.sort(ordinary, axis=1)[:, -2:]
        self.tau = .20*float(rms(top[:, 1]-top[:, 0]))
        d = len(net.a)
        self.drive = rms(train.p.r[q*steps:(q+i)*steps, 0])
        self.rscale = .06*self.drive/(np.sqrt(d)*rms(train.p.h[q*steps:(q+i)*steps, 0])[:, None])
        self.oscale = (.6*self.tau/rms(train.h[iid]))[:, None]
        self.box = reshape_rows(train.p.box, counts, False, steps)
        self.y, self.x, self.z, self.h = [reshape_rows(a, counts, True, steps)
                                         for a in (train.y, train.x, train.z, train.h)]
        self.single = reshape_rows(train.p.h[train.data.owner, train.data.order], counts, True, steps)
        self.sham = rng(sham, 4).permuted(self.y, axis=1)
        self.seed = seed

    def fit(self, arm, lam=WEIGHTS, marks=MARKS):
        net = self.net
        d, n = len(net.a), len(net.O)
        scale = .05*self.drive
        if arm == 'readout':
            w = np.zeros((d, n))
        elif arm in ('single', 'tied', 'iidR'):
            w = np.zeros((d, d))
        else:
            features = self.train.p.features('P' if arm == 'locked' else arm)
            if arm == 'locked':
                minus, plus = (reshape_rows(v, self.counts, False, self.steps)
                               for v in protected(self.train.p, net))
            mat = design(features)
            f = reshape_rows(linear(features, mat), self.counts, False, self.steps)
            w = np.zeros((f.shape[2], d))
        q = self.counts[0]
        y = self.sham if arm == 'shuffle' else self.y
        x = self.x
        if arm == 'iidR':
            x = rng(self.seed, 8).standard_normal(self.x.shape)
            y = x.argsort(2)[:, :, -2]
        m = np.zeros_like(w)
        v = np.zeros_like(w)
        best = None
        utility = np.array([.12, 1., .05])
        best_val = self.base@utility
        for k in range(self.steps):
            if arm == 'readout':
                z = self.h[k]@(net.O.T+w*self.oscale)
            elif arm in ('tied', 'iidR'):
                edit = Net(net.a, net.R+(w*self.rscale).T, net.O)
                history = edit.feed(x[k], True)
                z = history[-1]@net.O.T
            else:
                if arm == 'single':
                    shift = self.single[k]@(w*self.rscale)
                else:
                    u = np.tanh(f[k]@w)
                    width = scale if arm == 'constant' else self.box[k]
                    if arm == 'locked':
                        width = np.where(u > 0., plus[k], minus[k])
                        if k == 0:
                            width = .5*(minus[k]+plus[k])
                    shift = (u*width)[self.owner]
                hidden = np.maximum(self.z[k]+shift, 0.)
                z = hidden@net.O.T
            if arm == 'iidR':
                grad = z/self.tau
                grad -= grad.max(1, keepdims=True)
                np.exp(grad, out=grad)
                grad /= grad.sum(1, keepdims=True)
                grad[np.arange(len(grad)), y[k]] -= 1.
                grad /= len(grad)*self.tau
            else:
                grad = loss_grad(z, y[k], *self.counts, self.tau, lam=lam)
            if arm == 'readout':
                g = (self.h[k].T@grad)*self.oscale
            elif arm in ('tied', 'iidR'):
                g = bptt(grad@net.O, history, edit.R)*self.rscale
            else:
                drive = (grad@net.O)*(hidden > 0)
                if arm == 'single':
                    g = (self.single[k].T@drive)*self.rscale
                else:
                    summed = np.vstack((drive[:4*q].reshape(q, 4, d).sum(1), drive[4*q:]))
                    g = f[k].T@(summed*width*(1.-u*u))
            t = k+1
            lr = RATES.get(arm, .018)*(.10+.90*(1.-k/self.steps))
            m = .9*m+.1*g
            v = .999*v+.001*g*g
            w = (1.-lr*.005)*w-lr*(m/(1.-.9**t))/(np.sqrt(v/(1.-.999**t))+1.e-8)
            if t not in marks and t != self.steps:
                continue
            if arm == 'readout':
                beta = w*self.oscale
            elif arm in ('single', 'tied', 'iidR'):
                beta = w*self.rscale
            else:
                beta = mat@w
            assert np.isfinite(beta).all()
            for dose in (.5, 1.):
                r = Rule(arm, beta, scale, t, dose, self.base)
                r.score = perf(r.scores(net, self.valid), self.valid.y, self.valid.data.counts)
                val = r.score@utility
                if val > best_val:
                    best, best_val = r, val
        # Always retain the unselected final direction for the magnitude-matched sham.
        return best or Rule(arm, beta, scale, t, 0., self.base)
