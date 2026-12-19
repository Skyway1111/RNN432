"""Independent checks of fixed-mask Hessians, differential Adam and finite edited paths."""
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch

from experiment import (CUT, DEV, END, MOVES, PREFIX, REAL, STEP, VAR, build, check_baseline, forks,
                        initial, prefix, suffix)
from experiments.tiny_feedback import check
from az import tiny


def hessian(w, data):
    g, h = np.zeros(8), np.empty((8, 8))
    build()[1].inspect(w, data, 0, g, h)
    return g, h


def autograd(w, data):
    x, y = torch.from_numpy(data)
    weights = torch.tensor(np.r_[w[:6], w[8:]-w[6:8]], requires_grad=True)
    def loss(w):
        a, r, d = w[:2], w[2:6].reshape(2, 2), w[6:]
        h = torch.relu(x[:, None]*a)
        z = torch.relu(h @ r.T + y[:, None]*a) @ d
        return torch.nn.functional.binary_cross_entropy_with_logits(z, (y < x).double())
    grad = torch.autograd.grad(loss(weights), weights)[0]
    return grad.numpy(), torch.autograd.functional.hessian(loss, weights).numpy()


def block(seed, p):
    import json
    train, lib = build()
    rng = np.random.default_rng(0)
    rng.bit_generator.state = json.loads(p["rng"])
    data = rng.standard_normal((128, 2, 1024))
    k = abs(p["family"][1, 0, 0, :2]).argmax()
    K, J = 2+3*k, 5-3*k
    source = p["family"][1, 0]
    family = source[None].repeat(5, 0)
    step = 2.**-25
    family[1:, 0, :2] += MOVES*step
    v = np.zeros((len(VAR), 2, 3, 8))
    v[:, :, 0, :2] = np.eye(2)
    ev = np.full((len(REAL), 4, 6), END+1, np.int32)
    te = np.full((len(VAR), 2, 2), END+1, np.int32)
    stats, error = np.zeros(20), np.zeros(4)
    # Larger synthetic differences ensure all controls are tested even on quiet paths.
    fork = forks(family[None])[0]
    fork[:, 0] += np.random.default_rng(seed+6000000).normal(size=(33, 10))*1e-5
    copy = fork.copy()
    near = lib.advance(train, PREFIX, len(data), k, 1, data, family, fork, v, ev, te, stats, error)
    assert near == 0 and error.max() < 1e-12
    assert (ev[0, :, 3:5] > END).all(), ev[0]
    central = (family[1::2]-family[2::2])/(2*step)
    delta = v[0]
    numeric = np.concatenate([central[:, :, :6], central[:, :, 8:]], axis=2)
    numeric[:, 0, 6:] -= central[:, 0, 6:8]
    fd = abs(delta-numeric).max()
    assert fd < 1e-4, fd

    def run(state, data, t):
        out = np.empty((len(data), len(state), 10))
        train(t, len(data), len(state), data, state, out, np.zeros((len(state), 2), np.int32))
        return out

    base = np.concatenate([source[None, 0], run(source[None].copy(), data, PREFIX)[:, 0]])
    hs = np.array([hessian(w, x)[1] for w, x in zip(base, data)])
    avg = hs[:, K, K].mean()
    q = source[None].copy()
    vec = np.zeros((2, 3, 8))
    vec[:, 0, :2] = np.eye(2)
    for i, x in enumerate(data):
        t = PREFIX+i
        eta = .04/np.sqrt(2)*t/END*.01**(2*t/2**20)
        decay, bias = 1.-.001*eta, 1/np.sqrt(1.-.999**(t+1))
        before = copy.copy()
        run(copy, data[i:i+1], t)
        old = q.copy()
        run(q, data[i:i+1], t)
        m, s = q[0, 1:, :][:, [0, 1, 2, 3, 4, 5, 8, 9]]
        g = (m-.9*old[0, 1, [0, 1, 2, 3, 4, 5, 8, 9]])*10
        dw, dm, dv = vec.transpose(1, 0, 2)
        gradient = dw @ hs[i].T
        dm[:] = .9*dm+.1*gradient
        dv[:] = .999*dv+.002*g*gradient
        r = np.sqrt(s)*bias
        dw[:] = decay*dw - eta*np.r_[np.ones(6), 2., 2.]*(dm-m*dv*bias*bias/(2*r*(r+1e-8)))/(r+1e-8)

        # Rebuild one block of independent delta and step arithmetic.
        for group in range(7):
            for arm in range(4*group, 4*group+4):
                w, m1, v1 = copy[arm]
                oldw, m0, v0 = before[arm]
                l = J if group == 1 else K
                delta = (base[i+1, l]-decay*base[i, l]) - (w[l]-decay*oldw[l])
                if group <= 1:
                    w[l] += delta
                elif group <= 3:
                    w[J] += (1 if group == 2 else -1)*delta
                elif group == 4:
                    d = w-decay*oldw
                    target = d.copy()
                    target[K] += delta
                    w[:] = decay*oldw + np.linalg.norm(target)*d/np.linalg.norm(d)
                elif i == 0:   # W crossed on the first update in every synthetic trial.
                    replace = avg if group == 5 else hs[63, K, K]
                    g0 = 10*(m1[K]-.9*m0[K])+(replace-hs[i, K, K])*(oldw[K]-base[i, K])
                    m1[K] = .9*m0[K]+.1*g0
                    v1[K] = .999*v0[K]+.001*g0**2
                    w[K] = decay*oldw[K]-eta*m1[K]/(bias*np.sqrt(v1[K])+1e-8)
        copy[28:, 0] = (before[28:, 0]+copy[28:, 0])/2
    assert (ev[6:8, :, 0] == PREFIX+1).all()
    err = abs(copy-fork).max()
    tangent = abs(vec-v[0]).max()
    assert err < 2e-9 and tangent < 1e-11, (err, tangent)
    print("128-step D replay", seed, "max discrepancy central/tangent, NumPy/tangent, controls", fd,tangent,err)


def main():
    torch.set_num_threads(1)
    check()
    build()
    rng = np.random.default_rng(42)
    errors = []
    for seed in range(5):
        w = tiny.initial(seed)
        for u in [w, w*10]:
            data = rng.standard_normal((2, 1024))
            a, b = hessian(u, data)
            g, h = autograd(u, data)
            errors.append([abs(g-a).max(), abs(h-b).max()])
    p = prefix(943075, tiny.initial(943075), 0.)
    z = suffix(p)
    for arm in z["final"]:
        np.testing.assert_array_equal(arm[0:33], np.broadcast_to(arm[0], (33, 10)))
        np.testing.assert_array_equal(arm[33:], np.broadcast_to(arm[33], (5, 10)))
    assert np.all(z["event"][:, :, :, :5] > END)
    print("zero edit: no weight, sign or gate divergence; every endpoint identical to matched reference")
    block(943075, p)
    starts = [(s, tiny.initial(s)) for s in DEV]
    def measured(pair):
        seed, w = pair
        a = time.thread_time()
        p = prefix(seed, w)
        b = time.thread_time()
        s = suffix(p)
        c = time.thread_time()
        simple = suffix(p, False)
        d = time.thread_time()
        np.testing.assert_array_equal(s["final"][:, :5], simple["final"][:, :5])
        np.testing.assert_array_equal(s["event"][:, 0], simple["event"][:, 0])
        check_baseline(seed, w, p, s)
        return p, s, (b-a, c-b, d-c)

    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(measured, starts))
    for (seed, w), (p, s, cpu) in zip(starts, rows):
        for y in [p["family"][1, 0, 0], s["final"][1, 0]]:
            data = rng.standard_normal((2, 1024))
            a, b = hessian(y, data)
            g, h = autograd(y, data)
            errors.append([abs(g-a).max(), abs(h-b).max()])
        print("development", seed, "D first W by real/tangent", s["event"][1, :, :, 0].min(1),
              s["tangent"][1, :, :, 0].min(1), "sham errors, ambiguous mask count", s["err"].max(0))
    print("development stock exact unedited U,D cut, prefix and full, controlled vs plain bitwise", len(rows))
    print("max discrepancy vs torch autograd gradient, Hessian", np.max(errors, 0))
    assert np.max(errors) < 1e-9
    print("mean CPU s per seed prefix, controlled and plain suffix",np.mean([r[-1] for r in rows], 0))


if __name__ == "__main__":
    main()
