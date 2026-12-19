"""Do forecasts made at initialization predict how the connections and decisions develop?

Finding: research/findings/formation.md
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
import torch

from az.field import direction, forecast, grid, pack, unpack
from az.zoo import checkpoint, flat, initialize
from experiments.reversal import advance

SIZES = ((2, 2), (4, 3), (16, 10))
SEEDS = range(644000, 644064)
TIMES = (128, 256, 512, 1024, 2048, 4096)
PARTS = ("label", "sum", "additive", "linear", "last")


def train(args):
    net, seed = args
    d, n = net[0].hidden_size, net[1].out_features
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=.04/np.sqrt(d), weight_decay=.001)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1., t/16384)*max(.01, .01**(2*t/2**20)))
    snapshots = [flat(net)]
    for t in range(TIMES[-1]):
        x = torch.randn(1024, n, generator=rng)
        y = x.argsort(-1)[:, -2]
        opt.zero_grad(set_to_none=True)
        _, h = net[0](x[..., None])
        torch.nn.functional.cross_entropy(net[1](h[0]), y).backward()
        opt.step()
        schedule.step()
        if t+1 in TIMES:
            snapshots.append(flat(net))
    return np.stack(snapshots)


def predict(seed, size):
    w = unpack(flat(initialize(seed, size)), *size)
    return np.stack([forecast(w, part, TIMES) for part in PARTS])


def agree(a, b):
    return ((1 + np.sign(a)*np.sign(b))/2).mean(-1)


def interval(name, x):
    idx = np.random.default_rng(644200).integers(len(x), size=(10000, len(x)))
    lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
    print(f"{name:34} {x.mean(): .5f} [{lo: .5f},{hi: .5f}]")


def report(size, pred, actual, repeat):
    d, n = size
    print("size", size, "prediction sha256", sha256(pred.tobytes()).hexdigest())
    assert np.isfinite(pred).all() and np.isfinite(actual).all() and np.isfinite(repeat).all()
    assert np.array_equal(actual[:len(repeat), 0], repeat[:, 0])
    start = actual[:, :1]
    move = actual[:, 1:] - start
    rival = repeat[:, 1:] - repeat[:, :1]
    force = np.stack([direction(unpack(w, d, n), grid(n, 768990), "label")[0] for w in start[:, 0]])
    estimates = dict(zip(PARTS, pred.transpose(1, 0, 2, 3)))
    changes = {key: w-start for key, w in estimates.items()}
    changes.update(initial=force[:, None], observed128=move[:, :1], repeat=rival)
    print("Cumulative change sign agreement at", TIMES)
    rates = {key: agree(v, move[:len(v)]) for key, v in changes.items()}
    for key, rate in rates.items():
        print(f"{key:12}", *(f"{v:.5f}" for v in rate.mean(0)))

    print("Per-seed mean and paired bootstrap 95% limits")
    interval("full at 1024", rates["label"][:, 3])
    interval("full - initial at 1024", (rates["label"]-rates["initial"])[:, 3])
    interval("sum - additive at 1024", (rates["sum"]-rates["additive"])[:, 3])
    interval("full - additive at 1024", (rates["label"]-rates["additive"])[:, 3])
    interval("full - additive at 4096", (rates["label"]-rates["additive"])[:, -1])
    interval("full at 4096", rates["label"][:, -1])
    recurrent = slice(d, d+d*d)
    interval("full recurrent at 4096", agree(changes["label"][:, -1, recurrent], move[:, -1, recurrent]))

    print("4096 method, sign on 2048 to 4096 change, total displacement cosine and relative L2 error")
    for key in [*PARTS, "repeat"]:
        v = changes[key]
        truth = move[:len(v)]
        step = agree(v[:, -1]-v[:, -2], truth[:, -1]-truth[:, -2])
        a, b = v[:, -1], truth[:, -1]
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        cosine = (a*b).sum(1)/(na*nb)
        relative = np.linalg.norm(a-b, axis=1)/nb
        print(f"{key:12} {step.mean():.5f} {cosine.mean():.5f} {relative.mean():.5f}")

    x = np.random.default_rng(644100+n).normal(size=(4096, n))
    y = x.argsort(1)[:, -2]

    def choices(rows):
        def decide(w):
            return (advance(w, np.zeros((len(x), d)), x) @ w.Wo.T).argmax(1)
        return np.stack([decide(unpack(v, d, n)) for v in rows])

    truth = choices(actual[:, -1])
    accuracy = (truth == y).mean(1)
    print(f"4096 updates, actual mean accuracy {accuracy.mean():.5f}")
    print("method, accuracy, MAE, agreement, agreement on actual mistakes (pooled)")
    answers = {key: choices(rows[:, -1]) for key, rows in estimates.items()}
    answers.update(perfect=np.broadcast_to(y, truth.shape), repeat=choices(repeat[:, -1]))
    error, same = {}, {}
    for key, z in answers.items():
        acc = (z == y).mean(1)
        target = truth[:len(z)]
        error[key] = abs(acc-accuracy[:len(z)])
        same[key] = (z == target).mean(1)
        wrong = (z == target)[target != y].mean()
        print(f"{key:12} {acc.mean():.5f} {error[key].mean():.5f} {same[key].mean():.5f} {wrong:.5f}")
    interval("full - additive MAE", error["label"]-error["additive"])
    interval("full - additive agreement", same["label"]-same["additive"])
    interval("full - perfect agreement", same["label"]-same["perfect"])
    interval("full - repeat on same starts", same["label"][:len(repeat)]-same["repeat"])


def preflight(size):
    for j in range(5):
        np.testing.assert_array_equal(flat(initialize(j, size)), pack(checkpoint(j, 0, size)))
    w = checkpoint(0, 0, size)
    design = grid(size[1], 768990)
    x = torch.tensor(design[0])
    net = initialize(0, size).double()
    _, h = net[0](x[..., None])
    target = x.argsort(-1)[:, -2]
    loss = torch.nn.functional.cross_entropy(net[1](h[0]), target)
    loss.backward()
    g = np.concatenate([p.grad.numpy().ravel() for p in net.parameters()])
    np.testing.assert_allclose(direction(w, design, "label")[0], -g, rtol=0, atol=1e-12)


def run(size, seeds):
    preflight(size)
    pred = np.stack([predict(s, size) for s in seeds])
    jobs = [(initialize(s, size), s+offset) for group, offset in [(seeds, 1000000), (seeds[:16], 2000000)] for s in group]
    with ThreadPoolExecutor(2) as pool:
        paths = np.stack(list(pool.map(train, jobs)))
    report(size, pred, paths[:len(seeds)], paths[len(seeds):])
    grid.cache_clear()


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(f"CPU FP32 ARC, seeds {SEEDS}, data +1000000, first 16 repeat +2000000, batch 1024")
    print("FP64 forecast, Sobol seed 768990 + block, 8 updates per block, 256 antithetic pairs")
    print("4096 evaluation draws PCG64 644100+n, 10000 training seed resamples PCG64 644200")
    for size in SIZES:
        run(size, SEEDS)
