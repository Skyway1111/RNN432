"""Small-batch transfer, with a 16x faster step clock than the ordinary learners."""
import sys
from time import process_time

import numpy as np
import torch

from az import zoo
from az.native import F32, INT, kernel
from common import FLAGS, archive, persist

STEPS = 65536


def schedule():
    t = np.arange(STEPS, dtype=float)
    lr = 0.01 * np.minimum(t / 1024, 1) * np.maximum(0.01 ** (2 * t / STEPS), 0.01)
    return np.stack([1 - 0.001 * lr, lr / (1 - 0.9 ** (t + 1)), (1 - 0.999 ** (t + 1)) ** -0.5], 1).astype("f")


def advance(x, rates, state):
    fn = kernel(__file__, "train", (INT, F32, F32, F32, F32), *FLAGS)
    g = np.empty(432, "f")
    fn(len(x), x, rates, state, g)
    return g


def run(seed, rng_key, steps):
    w = np.zeros((3, 432), "f")
    w[0] = zoo.flat(zoo.initialize(seed))
    rng = np.random.default_rng(rng_key)
    rates = schedule()
    for t in range(0, steps, 512):
        x = rng.standard_normal((min(steps - t, 512), 10, 64), dtype=np.float32)
        advance(x, rates[t:], w)
    assert np.isfinite(w).all()
    return w


def pilot():
    print("archive", archive().shape)
    net = zoo.initialize(5439010)
    s = np.zeros((3, 432), "f")
    s[0] = zoo.flat(net)
    x = np.random.default_rng(5439011).standard_normal((1, 10, 64), dtype="f")
    batch = torch.from_numpy(x[0].T.copy())
    labels = batch.sort(dim=1, stable=True).indices[:, -2]
    # Compare a nonzero update with fresh moments, and explicit tied rows.
    for tied in (False, True):
        if tied:
            batch[:, 4:7] = 3
            labels = batch.sort(dim=1, stable=True).indices[:, -2]
            x[0] = batch.numpy().T
        s[0] = zoo.flat(net)
        opt = torch.optim.AdamW(net.parameters(), lr=.0003, weight_decay=.001)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 1.)
        ref = net, opt, sched
        zoo.update(ref, batch, labels)
        ref_g = torch.nn.utils.parameters_to_vector(p.grad for p in net.parameters()).detach().numpy()
        s[1:] = 0
        rates = np.array([[1-.0003*.001,.0003/.1,1/np.sqrt(.001)]], "f")
        g = advance(x, rates, s)
        print("torch tied", tied, "max gradient/state diff", np.max(abs(g - ref_g)), np.max(abs(s-zoo.snapshot(ref))))
        np.testing.assert_allclose(g, ref_g, atol=3e-7, rtol=1e-4)
        np.testing.assert_allclose(s, zoo.snapshot(ref), atol=2e-6, rtol=1e-5)
    t = process_time()
    w = run(5439012, 5439013, 2048)
    print("pilot training 2048 steps", process_time() - t, "finite", np.isfinite(w).all())


def fit(lo, hi):
    t = process_time()
    states = []
    for i in range(lo, hi):
        states.append(run(5430000 + i, [5430200, i], STEPS))
        print("seed", i + 5430000, "elapsed CPU", round(process_time() - t, 3))
    persist(f"fresh{lo}", seeds=np.arange(5430000+lo, 5430000+hi), state=np.stack(states))


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "pilot":
        pilot()
    else:
        fit(*map(int, sys.argv[1:]))
