"""How does learning change if a scalar utility matches each one-input conditional?

Finding: research/findings/utility.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cache
from hashlib import sha256
from math import comb

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import logsumexp, ndtr, roots_legendre

from az import field, utility
from az.zoo import flat, initialize, training, update
from experiments.formation import TIMES, agree, preflight
from experiments.reversal import advance, cases, measure
from experiments.teaching import contrasts

SEEDS = range(805000, 805032)
MAIN = ("N", "Q", "S", "H", "R", "NQ", "QN")
EXTRA = ("S0", "K", "J", "J0")
FORECAST = ("label", "utility", "sham")


@cache
def table(n):
    x = np.arange(-32768, 32769, dtype=float)/4096
    return torch.tensor(utility.calibrate(n)(ndtr(x)), dtype=torch.float32)


def labels(x, y, shuffle, sample):
    size, n = x.shape
    row = torch.arange(size)
    u = (x*4096+32768).clamp_(0, 65535.99)
    i = u.long()
    g = table(n)
    q = torch.lerp(g[i], g[i+1], u-i)
    q /= q.sum(-1, keepdim=True)

    # Swap the true label into its own slot in a uniformly shuffled row.
    perm = torch.rand(x.shape, generator=shuffle).argsort(-1)
    j = (perm == y[:, None]).to(torch.int8).argmax(1)
    perm[row, j], perm[row, y] = perm[row, y], y
    s = q.gather(1, perm)
    cut = torch.rand((size, 1), generator=sample)
    hard = (q[:, :-1].cumsum(1) <= cut).sum(1)
    ans = dict(N=y, Q=q, S=s, H=hard)
    if n == 10:
        def smooth(v):
            p = ((1-v)/(n-1))[:, None].expand(-1, n).clone()
            p[row, y] = v
            return p

        v = q[row, y]
        order = (torch.arange(n)[None, :] + (y.roll(1)-y)[:, None]) % n
        ans.update(S0=smooth(v), K=smooth(torch.full_like(v, .30863)),
                   J=s.roll(1, 0).gather(1, order), J0=smooth(v.roll(1)))
    return ans


def train(job, times=TIMES, split=2048):
    net, seed = job
    n = net[1].out_features
    arms = MAIN + (EXTRA if n == 10 else ())
    data, repeat, shuffle, sample = (torch.Generator().manual_seed(seed+j*1000000) for j in range(1, 5))
    states = {k: training(deepcopy(net)) for k in arms if k not in ("NQ", "QN")}
    history = []
    for t in range(times[-1]):
        if t == split:
            for key in ("NQ", "QN"):
                model, opt, schedule = deepcopy(states[key[0]])
                assert schedule.optimizer is opt and opt.state[next(model.parameters())]["step"] == split
                states[key] = model, opt, schedule
        x = torch.randn(1024, n, generator=data)
        other = torch.randn(1024, n, generator=repeat)
        targets = labels(x, x.argsort(-1)[:, -2], shuffle, sample)
        targets.update(R=other.argsort(-1)[:, -2], NQ=targets["Q"], QN=targets["N"])
        for key, state in states.items():
            update(state, other if key == "R" else x, targets[key])
        if t+1 in times:
            history.append(np.stack([flat(states.get(key, states[key[0]])[0]) for key in arms]))
    path = np.stack(history, axis=1)
    assert np.isfinite(path).all()
    np.testing.assert_array_equal(path[5:7, :times.index(split)+1], path[:2, :times.index(split)+1])
    return path


def check(size):
    preflight(size)
    d, n = size
    u, w = roots_legendre(1024)
    u, w = (1+u)/2, w/2
    err = abs(utility.marginal(utility.calibrate(n)(u), w, n, .1)-utility.posterior(u, n))
    x = torch.randn(131072, n, generator=torch.Generator().manual_seed(804999))
    y = x.argsort(1)[:, -2]
    a = labels(x, y, torch.Generator(), torch.Generator())
    diff = abs(a["Q"].numpy()-utility.target(x.double().numpy()))
    assert err.max() < 3e-11 and diff.max() < 1e-5
    print("calibration max, weighted mean, lookup max, mean L1", err.max(), w @ err, diff.max(), diff.sum(1).mean())
    for key in a:
        if a[key].ndim == 2:
            assert a[key].min() >= 0 and (a[key].sum(1)-1).abs().max() < 1e-6
    row = torch.arange(len(x))
    assert torch.equal(a["Q"].sort(1).values, a["S"].sort(1).values)
    assert torch.equal(a["Q"][row, y], a["S"][row, y])
    if n == 10:
        assert torch.equal(a["J"].sort(1).values, a["S"].roll(1, 0).sort(1).values)
        assert torch.equal(a["S0"][row, y], a["S"][row, y])
        assert torch.equal(a["J0"][row, y], a["J"][row, y])
    small = train((initialize(0, size), 0), (64, 128), 64)
    assert (abs(small[:2, 1]-small[5:7, 1]).max(1) > 1e-5).all()


def predict(starts, size):
    def single(v):
        w = field.unpack(v, *size)
        return np.stack([field.forecast(w, part, TIMES, design=utility.design) for part in FORECAST])

    return np.stack([single(v) for v in starts])


def interval(label, v):
    i = np.random.default_rng(805200).integers(len(v), size=(10000, len(v)))
    lo, hi = np.quantile(v[i].mean(1), [.025, .975])
    print(f"{label:35} {v.mean(): .6f} [{lo: .6f}, {hi: .6f}]")


def connections(size, starts, actual, pred):
    d, n = size
    delta = actual-starts[:, None, None]
    f = pred-starts[:, None, None]
    for j, name in enumerate(MAIN[1:], 1):
        print("N vs", name, agree(delta[:, 0], delta[:, j]).mean(0).round(5))
    for j, name in enumerate(FORECAST):
        print("forecast", name, agree(f[:, j], delta[:, j]).mean(0).round(5))
    q = agree(delta[:, 0], delta[:, 1])
    interval("512 N Q", q[:, 2])
    interval("1024 N Q", q[:, 3])
    for j in [2, 3]:
        interval(f"512 N Q minus N {MAIN[j]}", q[:, 2]-agree(delta[:, 0, 2], delta[:, j, 2]))

    design = utility.design(n, 768990)
    g = np.stack([[field.direction(field.unpack(w, d, n), design, part)[0]
                   for part in FORECAST[:2]] for w in starts])
    a = pred[:, 0]-pred[:, 1]
    b = actual[:, 0]-actual[:, 1]
    initial = (g[:, 0]-g[:, 1])[:, None]
    other = (b.sum(0)-b)/(len(b)-1)
    full = agree(a, b)
    for name, guess in [("N-Q", a), ("initial", initial), ("other starts", other)]:
        rate = agree(guess, b)
        print(name, rate.mean(0).round(5))
        interval("4096 "+name, rate[:, -1])
        if guess is not a:
            interval("4096 full minus "+name, (full-rate)[:, -1])
    a, b = a[:, -1], b[:, -1]
    for name, s in [("Wi", slice(d)), ("Wh", slice(d, d+d*d)), ("Wo", slice(d+d*d, None))]:
        interval("4096 N-Q "+name, agree(a[:, s], b[:, s]))
    norm = np.linalg.norm(b, axis=1)
    interval("relative error", np.linalg.norm(a-b, axis=1)/norm)
    interval("cosine", (a*b).sum(1)/np.linalg.norm(a, axis=1)/norm)


def order_means(n):
    def moment(i):
        def density(x):
            return n*comb(n-1, i)*np.exp(-x*x/2)/np.sqrt(2*np.pi)*ndtr(x)**i*ndtr(-x)**(n-1-i)
        return quad(lambda x: x*density(x), -12, 12)[0]

    return np.array([moment(i) for i in range(n)])


def evaluate(size, paths, count=32768):
    d, n = size
    x = np.random.default_rng(805100+n).standard_normal((count, n))
    q = utility.target(x)
    y = x.argsort(1)[:, -2]
    order = order_means(n)[x.argsort(1).argsort(1)]
    flip = x-2*x.mean(1, keepdims=True)
    row = np.arange(count)
    target = contrasts(x).sum(2)
    quartet = cases(n-1, 1, 805300+n, min(count, 4096))
    h = np.zeros((count, d))
    stats = np.full((*paths.shape[:3], 10), np.nan)
    choices = np.empty((*paths.shape[:2], count), np.int8)
    for i, j, t in np.ndindex(paths.shape[:3]):
        w = field.unpack(paths[i, j, t], d, n)
        z = advance(w, h, x) @ w.Wo.T
        chosen = z.argmax(1)
        zy = z[row, y]
        stats[i, j, t, :4] = ((chosen == y).mean(), (zy-(z*q).sum(1)).mean(),
                              (logsumexp(z, axis=1)-zy).mean(), target[row, chosen].mean())
        if t == len(TIMES)-1:
            choices[i, j] = chosen
            high, low, _, _, pair, joint, *_ = measure(w, quartet)
            flipped, ordered = [(advance(w, h, v) @ w.Wo.T).argmax(1) for v in (flip, order)]
            stats[i, j, t, 4:] = ((flipped != chosen).mean(), (ordered == y).mean(), high, low, pair, joint)
    return stats, choices


def decisions(stats, choices):
    names = MAIN + (EXTRA if stats.shape[1] > 10 else ()) + ("predN", "predQ", "predS")
    a, c = [dict(zip(names, v.swapaxes(0, 1))) for v in (stats, choices)]
    print("4096 accuracy I CE revision reflection template high low pair joint")
    for key in names:
        print(key, *[f"{v:.6f}" for v in a[key][:, -1].mean(0)])
    for i, label in enumerate(["accuracy", "I", "CE", "revision"]):
        print(label, TIMES)
        for key in names:
            print(key, a[key][:, :, i].mean(0).round(5))
    for k, label in enumerate(["accuracy", "I"]):
        z = {key: v[:, -1, k] for key, v in a.items()}
        for u, v in [("N", "Q"), ("QN", "Q"), ("N", "NQ"), ("Q", "S"), ("H", "Q")]:
            interval(f"4096 {label} {u}-{v}", z[u]-z[v])
        for u, v in [("N", "Q"), ("Q", "N")]:
            interval(f"{label} {u+v} closer to {v}", abs(z[u+v]-z[u])-abs(z[u+v]-z[v]))
        real = z["N"]-z["Q"]
        pred = z["predN"]-z["predQ"]
        loo = (real.sum()-real)/(len(real)-1)
        interval(label+" predicted N-Q", pred)
        interval(label+" signed error", pred-real)
        interval(label+" absolute error", abs(pred-real))
        interval(label+" absolute error - other starts", abs(pred-real)-abs(loo-real))
    interval("512 N-Q I", a["N"][:, 2, 1]-a["Q"][:, 2, 1])
    for u, v in [("N", key) for key in MAIN[1:]] + [(key, "pred"+key) for key in MAIN[:3]]:
        interval(f"same choice {u} {v}", (c[u] == c[v]).mean(1))
    change = c["N"] != c["Q"]
    both = (c["N"] == c["predN"]) & (c["Q"] == c["predQ"])
    interval("both choices on changed inputs", (both & change).sum(1)/change.sum(1))
    interval("both choices overall", both.mean(1))
    if "K" in a:
        print("Development controls on the same starts at 4096")
        for u, v in [("K", "N"), ("J", "K"), ("S0", "S"), ("S", "J"), ("J0", "K"), ("K", "S0")]:
            for k, label in [(0, "accuracy"), (1, "I"), (2, "CE"), (5, "template"), (9, "joint")]:
                interval(f"{label} {u}-{v}", a[u][:, -1, k]-a[v][:, -1, k])
            interval(f"same choice {u} {v}", (c[u] == c[v]).mean(1))


def report(size, starts, actual, pred):
    print("shape", size, "forecast SHA256", sha256(pred.tobytes()).hexdigest())
    connections(size, starts, actual, pred)
    decisions(*evaluate(size, np.concatenate([actual, pred], axis=1)))


def run(size):
    check(size)
    nets = [initialize(s, size) for s in SEEDS]
    starts = np.stack([flat(net) for net in nets])
    pred = predict(starts, size)
    field.grid.cache_clear()
    utility.design.cache_clear()
    with ThreadPoolExecutor(2) as pool:
        actual = np.stack(list(pool.map(train, zip(nets, SEEDS))))
    report(size, starts, actual, pred)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(f"Paired CPU FP32 AdamW, B1024 starts {SEEDS} at {TIMES}. Edits at 2048 retain moments.")
    print("torch streams seed + 1,2,3,4 million for data, repeat, shuffle, hard draw respectively")
    print("FP64 forecasts, 8-step blocks, scrambled Sobol 768990 + block and antithetic copy")
    print("32768 iid PCG64 805100+n, 4096 quartets 805300+n, paired 95% intervals 10000 draws 805200")
    for model_size in ((4, 3), (16, 10)):
        run(model_size)
