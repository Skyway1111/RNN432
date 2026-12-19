"""Independent derivatives, costs and trajectory replay."""
import numpy as np
import torch
from torch.nn.functional import cross_entropy

import field
from base import PILOT, data, digest, draw, log, pack, path, prefix, restore, store, zoo


def derivatives(w):
    x = np.random.default_rng(1739009).standard_normal((17, 10))
    y = field.teachers.labels(x)
    w = w.astype(np.float64)
    net = zoo.initialize(PILOT).double()
    torch.nn.utils.vector_to_parameters(torch.from_numpy(w.copy()), net.parameters())
    scores = net[1](net[0](torch.from_numpy(x)[..., None])[1][0])
    h, z = field.states(w, x)
    np.testing.assert_allclose(scores.detach(), z, atol=1e-12)

    def grad(val):
        return torch.cat([q.reshape(-1) for q in torch.autograd.grad(
                         val, tuple(net.parameters()), retain_graph=True)]).numpy()

    ce = {k: cross_entropy(scores, torch.from_numpy(y[k])) for k in 'NZ'}
    diff = grad(ce['Z']-ce['N'])-field.gradient(w, x, y['N'], y['Z'])
    assert np.max(abs(diff)) < 1e-12
    np.testing.assert_allclose(grad(ce['Z']), field.gradient(w, x, y['Z']), atol=1e-12)
    j = np.array([[grad(s) for s in row] for row in scores])
    jf = field.jacobian(w, x, h)
    np.testing.assert_allclose(jf, j, atol=2e-12)
    p = scores.softmax(dim=1).detach().numpy()
    fisher = np.array([np.diag(a)-np.outer(a, a) for a in p])
    H, K = field.curvature(w, x)
    href = (j.transpose(0, 2, 1) @ fisher @ j).mean(0)
    kref = (j.transpose(0, 2, 1) @ (np.eye(10)-.1) @ j).mean(0)/10
    np.testing.assert_allclose(H, href, atol=1e-11)
    np.testing.assert_allclose(K, kref, atol=1e-11)
    log('max_abs g,J,H,K', *(f'{np.max(abs(a)):.3g}' for a in [diff, jf-j, H-href, K-kref]))


def timings():
    if not path('fork', PILOT).exists():
        store(PILOT)
    b = data('fork', PILOT)
    w = b['fork'][0].astype(float)
    derivatives(w)
    contrast = field.contrast(w)
    log('contrast', np.linalg.norm(contrast, axis=1), np.corrcoef(contrast)[0, 1])
    H, K = field.curvature(w, field.sobol(1724002, 14))
    log('gram', np.trace(H), np.trace(K))
    for name in 'NZ':
        path = field.evolve(b['fork'], name)
        log('population', name, digest(path))
    st, rng = restore(PILOT, b)
    np.testing.assert_array_equal(pack(st), b['fork'])
    raw, g = prefix(PILOT)
    np.testing.assert_array_equal(pack(raw), b['fork'])
    for _ in range(64):
        for state, stream in ((st, rng), (raw, g)):
            x, y = draw(stream)
            zoo.update(state, x, y['Z'])
        np.testing.assert_array_equal(pack(st), pack(raw))
    log('all 64 restored Z states equal uninterrupted, including moments', digest(pack(st)))


if __name__ == '__main__':
    timings()
