"""Does noise confined to incorrect classes change learning through Adam's first or second moment?

Finding: research/findings/moments.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256

import numpy as np
import torch
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc
from torch.nn.functional import cross_entropy

from az import field
from az.zoo import flat, initialize, training, update
from experiments.formation import TIMES, agree
from experiments.reversal import advance, cases, measure

BATCH, N, D = 1024, 10, 16
C, NOISE = .30863, .65
ARMS = "KORPMVAL"
NAMES = [*ARMS, "predK", "predO"]
SEEDS = range(846000, 846032)
ROW = torch.arange(BATCH)


def targets(y, rival, repeat, coin):
    clean = torch.full((BATCH, N), (1-C)/(N-1))
    clean[ROW, y] = C

    def tilt(j, degree):
        hard = torch.zeros_like(clean)
        hard[ROW, j+(j >= y)] = 1-C
        hard[ROW, y] = C
        return torch.lerp(clean, hard, degree)

    return clean, tilt(rival, NOISE), tilt(repeat, NOISE), tilt(repeat, (coin < NOISE**2).float())


class Branch:
    def __init__(self, net):
        self.net = deepcopy(net)
        self.params = tuple(self.net.parameters())
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def snapshot(self):
        def vector(tensors):
            return torch.cat([p.flatten() for p in tensors]).double().numpy()

        return np.stack([flat(self.net), vector(self.m), vector(self.v)])

    def step(self, x, labels, t, key, goal):
        z = self.net[1](self.net[0](x[..., None])[1][0])
        mixed = key in "MVA"
        target = labels[ARMS.index(key) if key in "ORP" else 0]
        clean = torch.autograd.grad(cross_entropy(z, target), self.params, retain_graph=mixed)
        noisy = torch.autograd.grad(cross_entropy(z, labels[1]), self.params) if mixed else clean
        lr = .01*min(t/16384, 1)*max(.01, .01**(2*t/2**20))
        rate = lr/(1-.9**(t+1))
        correction = (1-.999**(t+1))**.5
        with torch.no_grad():
            if key in "OL":
                prev = [p.clone() for p in self.params]
            for p, m, v, g, e in zip(self.params, self.m, self.v, clean, noisy):
                a = e if key == "M" else g
                b = e if key == "V" else g
                m.lerp_(a, 1-.9)
                v.mul_(.999).addcmul_(b, b, value=1-.999)
                if key == "A":
                    diff = e-g
                    v.addcmul_(diff, diff, value=1-.999)
                denom = (v.sqrt()/correction).add_(1e-8)
                p.mul_(1-.001*lr).addcdiv_(m, denom, value=-rate)
            if key in "OL":
                def length():
                    return sum(((p-q).double()**2).sum() for p, q in zip(self.params, prev)).sqrt().item()

                size = length()
                if key == "O":
                    return size
                if size:
                    for p, q in zip(self.params, prev):
                        step = p-q
                        p.copy_(q).add_(step, alpha=goal/size)
                    return abs(length()-goal)/(1e-12+goal)
        return 0.


def train(job, times=TIMES, pilot=False):
    seed, net = job
    data, one, two, three = [torch.Generator().manual_seed(seed+j*1000000) for j in range(1, 5)]
    arms = {k: Branch(net) for k in ARMS}
    if pilot:
        stock = [training(deepcopy(net)) for _ in range(4)]
    history = []
    error = 0.
    for t in range(times[-1]):
        x = torch.randn(BATCH, N, generator=data)
        y = x.argsort(1)[:, -2]
        labels = targets(y, torch.randint(N-1, (BATCH,), generator=one),
                         torch.randint(N-1, (BATCH,), generator=two), torch.rand(BATCH, 1, generator=three))
        if pilot:
            for state, v in zip(stock, labels):
                assert v.min() >= 0 and (v.sum(1)-1).abs().max() < 1e-6
                assert torch.equal(v[ROW, y], labels[0][ROW, y])
                update(state, x, v)
        goal = None
        for key, arm in arms.items():
            value = arm.step(x, labels, t, key, goal)
            if key == "O":
                goal = value
            if key == "L":
                error = max(error, value)
        if t+1 in times:
            saved = np.stack([arm.snapshot() for arm in arms.values()])
            assert np.isfinite(saved).all()
            history.append(saved)
            if pilot:
                for j, (model, opt, _) in enumerate(stock):
                    np.testing.assert_array_equal(saved[j, 0], flat(model))
                    for col, label in [(1, "exp_avg"), (2, "exp_avg_sq")]:
                        stored = np.concatenate([opt.state[p][label].numpy().ravel() for p in model.parameters()])
                        np.testing.assert_array_equal(saved[j, col], stored)
    return np.stack(history), error


@lru_cache(maxsize=512)
def design(n, seed, noisy):
    u = qmc.Sobol(n+1, scramble=True, seed=seed).random_base2(8)
    x = ndtri(u[:, :n])
    x = np.concatenate([x, -x])
    y = x.argsort(1)[:, -2]
    clean = np.full_like(x, (1-C)/(n-1))
    clean[np.arange(len(x)), y] = C
    proxy = clean
    if noisy:
        k = np.tile((u[:, -1]*(n-1)).astype(int), 2)
        k = k+(k >= y)
        rival = np.eye(n)[k]*(1-C)+np.eye(n)[y]*C
        proxy = clean+NOISE*(rival-clean)
    return x, {"K": clean-1/n}, proxy


def predict(starts):
    out = []
    for noisy in (False, True):
        def grid(n, s):
            return design(n, s, noisy)

        path = np.stack([field.forecast(field.unpack(s, D, N), "K", TIMES, 846500, design=grid)
                         for s in starts])
        print("noisy second moment", noisy, "forecast SHA256", sha256(path.tobytes()).hexdigest())
        out.append(path)
        design.cache_clear()
    return np.stack(out, 1)


def check():
    y = torch.zeros(BATCH, dtype=torch.long)
    k = torch.arange(BATCH) % (N-1)
    a, b, _, c = [z[:N-1].numpy().astype(float) for z in targets(y, k, k, torch.zeros(BATCH, 1))]
    np.testing.assert_allclose(b.mean(0), a[0], rtol=0, atol=1e-7)
    np.testing.assert_allclose(b.T @ b, (c.T @ c)*NOISE**2+(1-NOISE**2)*(a.T @ a), rtol=0, atol=1e-7)
    print("Mean and covariance checked, squared noise", ((b-a)**2).sum(1).mean())
    for seed in (0, 1):
        _, err = train((seed, initialize(seed)), (1, 8, 128), True)
        print("Pilot", seed, "four arms and moments bitwise stock through 128, L norm error", err)


def evaluate(weights, seed):
    x = np.random.default_rng(seed).normal(size=(32768, N))
    row = np.arange(len(x))
    y = x.argsort(1)[:, -2]
    q = cases(9, 1, seed+1, 8192)
    h = np.zeros((len(x), D))
    stats = np.empty((*weights.shape[:-1], 5))
    for i, t in np.ndindex(len(weights), len(TIMES)):
        choices = []
        for j, p in enumerate(weights[i, :, t]):
            w = field.unpack(p, D, N)
            z = advance(w, h, x) @ w.Wo.T
            picked = z.argmax(-1)
            choices.append(picked)
            vals = measure(w, q)
            stats[i, j, t, :4] = [(picked == y).mean(), (logsumexp(z, axis=1)-z[row, y]).mean(), vals[4], vals[5]]
        stats[i, :, t, 4] = (np.stack(choices) == choices[1]).mean(1)
    return stats


def report(starts, weights, panels):
    idx = np.random.default_rng(846200).integers(len(starts), size=(20000, len(starts)))

    def ci(name, x):
        lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
        print(f"{name:32} {x.mean(): .6f} [{lo: .6f}, {hi: .6f}]")

    def other(x):
        return (x.sum(0)-x)/(len(x)-1)

    def norm(x):
        return np.linalg.norm(x, axis=1)

    def dot(x, y):
        return (x*y).sum(-1)

    def residual(x, v):
        return x-(dot(x, v)/dot(v, v))[:, None]*v

    path = dict(zip(NAMES, weights.swapaxes(0, 1)))
    scores = dict(zip(NAMES, panels.mean(0).swapaxes(0, 1)))
    print("Accuracy at", TIMES)
    for k in NAMES:
        print(k, scores[k][:, :, 0].mean(0).round(6))
    for t in (2, 5):
        print(TIMES[t], "arm accuracy CE pair joint same_choice_O same_sign_O displacement_L2")
        d = {k: p[:, t]-starts for k, p in path.items()}

        def val(k, col=0):
            return scores[k][:, t, col]

        def sign(k):
            return agree(d[k], d["O"])

        for k in NAMES:
            print(k, *np.round([*scores[k][:, t].mean(0), sign(k).mean(), norm(d[k]).mean()], 6))
        for a, b in ["VM", "VL", "VK", "RP"]:
            ci("same O choice "+a+"-"+b, val(a, 4)-val(b, 4))
        ci("same O sign V-M", sign("V")-sign("M"))
        ci("same O sign V-L", sign("V")-sign("L"))
        for a, b in ["KO", "KM", "VO", "KV", "MO", "AV", "PO", "PR", "LO", "LV", "KL"]:
            ci("accuracy "+a+"-"+b, val(a)-val(b))
        ci("K-V minus half K-O", (val("K")+val("O"))/2-val("V"))
        ci("K-O pair", val("K", 2)-val("O", 2))
        ci("K-O strict", val("K", 3)-val("O", 3))
        real, est = val("K")-val("O"), val("predK")-val("predO")
        ci("forecast accuracy K-O", est)
        ci("accuracy absolute error", abs(real-est))
        ci("absolute error minus other", abs(real-est)-abs(real-other(real)))
        for label, a in [("forecast", est), ("other", other(real))]:
            ci(label+" accuracy direction", (1+np.sign(a)*np.sign(real))/2)
        actual = d["K"]-d["O"]
        guess = d["predK"]-d["predO"]
        rate = agree(guess, actual)
        ci("forecast K-O sign", rate)
        ci("sign minus other", rate-agree(other(actual), actual))
        ci("cosine", dot(actual, guess)/norm(actual)/norm(guess))
        ci("relative error", norm(actual-guess)/norm(actual))
        print("Exploratory slowdown controls")
        for name, v in [("predK", d["predK"]), ("predK interval", path["predK"][:, t]-path["predK"][:, t-1]),
                        ("actual K", d["K"]), ("actual K-L", d["K"]-d["L"])]:
            a, b = residual(actual, v), residual(guess, v)
            ci("sign minus "+name, rate-agree(v, actual))
            ci("power after "+name, (norm(a)/norm(actual))**2)
            ci("residual cosine "+name, dot(a, b)/norm(a)/norm(b))
        print("panel K-O accuracy P-O accuracy same_O_choice V-M V-L R-P strict K-O")
        for j, v in enumerate(panels[:, :, :, t]):
            print(j, *np.round([a.mean() for a in [v[:, 0, 0]-v[:, 1, 0], v[:, 3, 0]-v[:, 1, 0],
                              v[:, 5, 4]-v[:, 4, 4], v[:, 5, 4]-v[:, 7, 4], v[:, 2, 4]-v[:, 3, 4],
                              v[:, 0, 3]-v[:, 1, 3]]], 6))


def header():
    print("FP32 CPU AdamW B1024", SEEDS, "data +1M, rival indices +2M/+3M, coin +4M, steps", TIMES)
    print("True mass", C, "noise", NOISE, "FP64 field design 846500+block")
    print("Two independent panels 32768 iid PCG64 846100,846110 and 8192 quartets each, seed+1")
    print("Paired start bootstrap 20000 resamples PCG64 846200, pointwise 95% limits")


if __name__ == "__main__":
    torch.set_num_threads(1)
    header()
    check()
    jobs = [(s, initialize(s)) for s in SEEDS]
    starts = np.stack([flat(net) for _, net in jobs])
    pred = predict(starts)
    with ThreadPoolExecutor(2) as pool:
        histories, errors = zip(*pool.map(train, jobs))
    print("Worst relative step length error", max(errors))
    actual = np.stack(histories)[:, :, :, 0].swapaxes(1, 2)
    weights = np.concatenate([actual, pred], 1)
    panels = np.stack([evaluate(weights, seed) for seed in (846100, 846110)])
    report(starts, weights, panels)
