"""Equal-length reachable prefix edits that preserve or perturb the fitted probe."""
import argparse

import numpy as np

from az.model import NAMES, load
from measure import TRAIN, delta, probe, rate, top
from state import Head, answer, same, small


def trace(w, x):
    h = np.zeros((len(x), 16))
    pre = []
    for token in x.T:
        pre.append(h @ w.Wh.T + token[:, None]*w.Wi)
        h = np.maximum(pre[-1], 0)
    return h, np.stack(pre, axis=1)


def directions(w, pre, beta, discarded, noise):
    # Restrict the Jacobian of both probe outputs to the four adjustable inputs.
    grad = beta
    jac = []
    for z in pre.transpose(1, 0, 2)[::-1]:
        grad = grad * (z[:, :, None] > 0)
        jac.append(w.Wi @ grad)
        grad = w.Wh.T @ grad
    jac = np.stack(jac[::-1], axis=1)
    u = np.arange(len(noise))[:, None]
    q, _ = np.linalg.qr(jac[u, discarded])
    d = noise.copy()
    d[:, 0] -= (q @ (q.transpose(0, 2, 1) @ d[:, 0, :, None])).squeeze(2)
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    result = np.zeros((len(d), 2, 6))
    for i in range(2):
        result[:, i][u, discarded] = d[:, i]
    return result


def shared_step(w, pre, x, second, d):
    # For each direction take the sign with more room. Cap at 1 and use the
    # smaller radius for both arms, backing off 5% from the first crossing.
    plus = np.ones(d.shape[:2])
    minus = plus.copy()

    def limit(base, slope):
        with np.errstate(divide="ignore", invalid="ignore"):
            root = -base[:, None, :] / slope
        np.minimum(plus, np.min(np.where(root > 0, root, 1.), axis=2), out=plus)
        np.minimum(minus, np.min(np.where(root < 0, -root, 1.), axis=2), out=minus)

    limit(x[:, :6] - second[:, None], d)
    h = np.zeros((len(d), 2, 16))
    for t, z in enumerate(pre.transpose(1, 0, 2)):
        dz = h @ w.Wh.T + d[:, :, t, None]*w.Wi
        limit(z, dz)
        h = dz * (z[:, None] > 0)
    d *= np.where(plus >= minus, 1., -1.)[:, :, None]
    return .95 * np.maximum(plus, minus).min(1)


def paired(w, head, x, noise, beta):
    h, pre = trace(w, x[:, :6])
    estimate = head.roll(x[:, :6])
    order = top(x[:, :6])
    keep = same(estimate, order)
    d = directions(w, pre, beta, np.argsort(-x[:, :6], axis=1)[:, 2:], noise)
    size = shared_step(w, pre, x, order.val[:, 1], d)
    origin = answer(w, x[:, 6:], h)
    out = []
    for arm in range(2):
        edited = x[:, :6] + size[:, None]*d[:, arm]
        assert np.allclose(np.linalg.norm(edited-x[:, :6], axis=1), size, atol=1e-13, rtol=1e-13)
        donor, donor_pre = trace(w, edited)
        assert np.array_equal(pre > 0, donor_pre > 0) and same(top(edited), order).all()
        keep &= same(estimate, head.roll(edited))
        moved = answer(w, x[:, 6:], donor) != origin
        out.extend((moved, np.linalg.norm((donor - h) @ beta, axis=1)))
    return np.column_stack((keep, size, *out))


def measure(name, x, train, noise):
    w = load(name)
    head = Head(small())
    beta = probe(w, train, 6)[:-1]  # constant intercept cancels
    groups = np.array_split(np.arange(len(x)), max(1, len(x)//4096))
    a = np.concatenate([paired(w, head, x[i], noise[i], beta) for i in groups])
    assert a[:, 3].max() < 1e-10
    b = a[a[:, 0] > 0]
    null, sham = b[:, 2] > 0, b[:, 4] > 0
    print(f"{name} retained={len(b)} excluded={len(a)-len(b)} mean step={b[:,1].mean():.5f}"
          f" probe L2 null max={a[:,3].max():.3g} sham mean={b[:,5].mean():.5f}")
    print(f"  class flips null={rate(null)} sham={rate(sham)} null-sham={delta(null,sham)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    n, seed = (512, 610518) if args.smoke else (65536, 610512)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 10))
    noise = rng.normal(size=(n, 2, 4))
    train = np.random.default_rng(TRAIN).normal(size=(32768, 10))
    print(f"EXPLORATORY t=6 Gaussian seed {seed} n={n}, same training data, prefix gates, top two and suffix.")
    print("Exclude if rolling state differs from exact top two on baseline or either arm. Probe matches to 1e-10.")
    for name in NAMES:
        measure(name, x, train, noise)
