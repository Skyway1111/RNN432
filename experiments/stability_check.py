"""Check the treatment and onset measurement by automatic differentiation and a new integral.
Finding: research/findings/stability.md
"""

import numpy as np
import torch
from scipy.integrate import quad

from az import overlap, stability
from experiments.instability import AGE, T, design, record


def cuts(w):
    a = w[..., :2]
    r = w[..., 2:6].reshape(*w.shape[:-1], 2, 2)
    d = w[..., 8:] - w[..., 6:8]
    S = -(d * a).sum(-1)
    x = np.array([1.0, -1.0])
    u = np.maximum(a[..., None, :] * x[:, None], 0.0)
    b = (u @ r.swapaxes(-1, -2)) @ d[..., None]
    return b[..., 0] / S[..., None], S


def offset(w):
    a = w[:2]
    d = w[8:] - w[6:8]
    S = -d @ a
    c = (torch.relu(w.new_tensor([[1.0], [-1.0]]) * a) @ w[2:6].reshape(2, 2).T @ d) / S
    return c


def expect(s, h, t):
    # Convolving with logistic noise, integrate its density exactly to numerical tolerance.
    b = s * np.hypot(h, 1.0)
    f = lambda z: 2 * np.exp(-z - 0.5 * (z / b) ** 2) / (1 + np.exp(-z)) ** 2
    m = quad(f, 0, 60, epsabs=2e-14, epsrel=2e-14)[0]
    return s / (2 * np.sqrt(2 * np.pi)) * (h / np.hypot(1, h) * m - t / np.sqrt(2))


def step(state, x, o, t, original):
    w, m, v = state
    a = torch.tensor(w, requires_grad=True)
    x = torch.tensor(x)
    h = torch.relu(x[0, :, None] * a[:2])
    g = torch.relu(x[1, :, None] * a[:2] + h @ a[2:6].reshape(2, 2).T)
    loss = torch.nn.functional.cross_entropy(g @ a[6:].reshape(2, 2).T, x.argmin(0))
    grad = torch.autograd.grad(loss, a)[0].numpy()
    z, s = cuts(w)
    c = offset(a)
    np.testing.assert_allclose(c.detach().numpy(), z, atol=1.0e-15)
    J = torch.autograd.functional.jacobian(offset, a).numpy()
    j = (x[0] < 0).long()
    if o[0] == 0:
        y = s * (x[0].abs() * c[j] - x[1])
        b = torch.nn.functional.binary_cross_entropy_with_logits(y, (x[1] < x[0]).double())
        r = torch.autograd.grad(b, c)[0].numpy() - [expect(s, z[0], 1), expect(s, z[1], -1)]
        grad -= r @ J
    beta = o[7]
    m = beta * m + (1 - beta) * grad
    v = 0.999 * v + 0.001 * grad**2
    vhat = original[2] / (1 - 0.999**AGE) if o[5] else v / (1 - 0.999 ** (t + 1))
    d = 1 / (np.sqrt(vhat) + 1.0e-8)
    dw = -0.001 * w - d * m
    if o[8]:
        lam, Q = np.linalg.eigh(J @ np.diag(d) @ J.T)
        k = 0 if o[8] == 2 else 1
        u = J.T @ Q[:, k]
        new = dw - 0.4 * (dw @ u) * d * u / lam[k]
        if o[8] == 3:
            dw *= np.linalg.norm(new) / np.linalg.norm(dw)
        else:
            dw = new
    eta = 0.04 / np.sqrt(2.0) * min(t / 16384.0, 1.0) * max(0.01 ** (2 * t / 1048576.0), 0.01) * o[6]
    return np.array([w + eta * dw, m, v])


def main():
    torch.set_num_threads(1)
    cfg = design()
    err = np.zeros((10, 3))
    replay = 0
    for s in (3320000, 3320025, 3320080, 3320139, 3320198, 3320264, 3320339, 3320382):
        src = next(overlap.checkpoints(s, [AGE]))
        path, bad = stability.follow(src, cfg, [s, 1], T, AGE)
        assert not bad.any()
        d, R, f, S, _ = stability.modes(path, cfg, AGE)
        records = record(d, R, f, S, cfg)
        q, _ = cuts(path[:, :, 0])
        amps = np.linalg.norm(q[1:] - q[:-1], axis=-1)
        roll = np.lib.stride_tricks.sliding_window_view(amps[1024:], 4, axis=0)
        ok = np.all(roll > 0.0006, axis=-1)
        burst = np.where(np.any(ok, axis=0), 1024 + np.argmax(ok, 0), T + 1)
        np.testing.assert_array_equal(burst, records[:, 1])
        lastE = ((q[-1024:] - [1, -1]) ** 2).sum(-1).mean(0)
        np.testing.assert_allclose(lastE, records[:, 7], rtol=1e-10, atol=1.0e-18)
        rng = np.random.default_rng([s, 1])
        picks = sorted({0, 1, 1024, 2215, 6143, 5012, *(int(t) for t in burst if t < T)})
        j = 0
        for end in picks:
            for _ in range((end - j) // 128):
                rng.standard_normal((128, 2, 1024))
            x = rng.standard_normal(((end - j) % 128 + 1, 2, 1024))[-1]
            j = end + 1
            got = np.stack([step(q, x, o, end + AGE, src) for q, o in zip(path[end], cfg)])
            err = np.maximum(err, np.max(abs(got - path[j]), axis=-1))
            replay += len(cfg)
        print("start", s, "burst steps", burst)
    print("independent one-step checks", replay, "largest residuals in weights, m, v", err)
    assert np.max(err) < 2e-10


if __name__ == "__main__":
    main()
