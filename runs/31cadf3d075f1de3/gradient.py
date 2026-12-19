"""Exploratory edit and added-noise RMS measured at common natural weights."""
import numpy as np
from scipy.special import ndtr, softmax
import torch as th

import pulse as p

DATES = (0, 512, 2048, 4096)
LABELS = ('M', 'S', 'C', 'F', 'A', 'K', 'D')
FIELDS = ('natural2', 'edit2', 'noise2', 'conditional_edit2', 'conditional_force2', 'cos', 'noise_cross')


def components(rng):
    x = rng.normal(size=(1024, 10))
    t = np.eye(10)[x.argsort(1)[:, -2]]-.1
    u = ndtr(x)
    prob = 9*(1-u)*u**8
    a = 10/9*(prob-prob.mean(1, keepdims=True))
    pi = rng.random(x.shape).argsort(1)
    pa = np.take_along_axis(a, pi, axis=1)
    pt = np.take_along_axis(t, pi, axis=1)
    s = np.where(rng.random((len(x), 1)) < p.RATIO, t, pt)
    return x, np.stack((t, a, pt-pa, s-p.RATIO*t, pa))


def fields(w, x, targets):
    """Six vector-Jacobian products in one traversal, ordered Wi, Wh, Wo."""
    wi, wh, wo = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
    h = [np.zeros((len(x), 16))]
    for v in x.T:
        h.append(np.maximum(0, h[-1] @ wh.T + v[:, None]*wi))
    soft = softmax(h[-1]@wo.T, axis=1)-.1
    v = np.concatenate((soft[None], targets), axis=0)
    go = v.transpose(0, 2, 1) @ h[-1]
    gi, gr = np.zeros((len(v), 16)), np.zeros((len(v), 16, 16))
    delta = v @ wo
    for t in range(9, -1, -1):
        delta *= h[t+1] > 0
        gr += delta.transpose(0, 2, 1) @ h[t]
        gi += x[:, t] @ delta
        delta = delta @ wh
    return np.concatenate((gi, gr.reshape(len(v), -1), go.reshape(len(v), -1)), axis=1)/len(x)


def check():
    net = p.model(1)[0].double()
    w = p.vector(net)
    x, targets = components(np.random.default_rng(785129))
    ab = fields(w, x, targets)
    z = p.logits(net, th.tensor(x))
    forces = [z.detach().softmax(1)-.1, *th.tensor(targets)]
    actual = []
    for v in forces:
        gs = th.autograd.grad(z, tuple(net.parameters()), v/len(x), retain_graph=True)
        actual.append(th.nn.utils.parameters_to_vector(gs).numpy())
    diff = abs(ab-np.stack(actual)).max()
    assert diff < 1e-12
    print(f'Common-state BPTT checked on s1 vs torch autograd, max discrepancy {diff:.3g}')


def stats(vals):
    prob, t, a, pb, sham, pa = vals
    natural = t-prob
    clean = np.stack((a, p.RATIO*t, np.sqrt(p.RATIO)*t, t, a, np.sqrt(p.RATIO)*t, t-a))
    noise = np.stack((pb, sham, pb, pb, t*0, t*0, pa))
    edit = clean-t
    force = edit+natural
    norm = np.linalg.norm
    cos = force@natural/(norm(force, axis=1)*norm(natural))
    def sq(y):
        return (y*y).sum(1)
    return np.stack((np.full(len(clean), natural@natural), sq(edit+noise), sq(noise),
                     sq(edit), sq(force), cos, (noise*edit).sum(1)), axis=-1)


def audit(count=8):
    with np.load(p.ROOT/'data.npz') as raw:
        w = raw['weights'][:, [p.KEYS.index(('N', t)) for t in DATES]].astype(float)
        seeds = raw['seeds']
    rng = np.random.default_rng(785130)
    samples = [components(rng) for _ in range(count)]
    table = np.array([[np.mean([stats(fields(v, *s)) for s in samples], axis=0)
                       for v in row] for row in w])
    assert np.isfinite(table).all()
    np.savez_compressed(p.ROOT/'grad.npz', values=table, fields=FIELDS, dates=DATES, arms=LABELS,
                        seeds=seeds, batch_count=count)
    print('Matched natural states', table.shape, 'per seed and step batches', count)


if __name__ == '__main__':
    import sys
    p.setup()
    check()
    if len(sys.argv) == 1:
        audit()
