"""Which matrix sets the comparison when different layers get opposing lessons?

Finding: research/findings/paths.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product

import numpy as np
import torch

from az import field, median, teachers
from az.zoo import flat, initialize, training, update
from experiments.formation import agree
from experiments.wrong_teacher import onset

SIZE = 4, 3
SEEDS = range(860000, 860064)
TIMES = (128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096)
ARMS = tuple(map("".join, product("NZ", repeat=3)))
BANKS = np.repeat(np.arange(3), [4, 16, 12])
Z = np.array([[k == "Z" for k in arm] for arm in ARMS])
MASKS = Z[:, BANKS]
GRID = 860800


def predict(net, times=TIMES):
    start = flat(net)
    w = field.unpack(start, *SIZE)
    paths = np.stack([teachers.forecast(w, times, mask, GRID) for mask in MASKS])
    initial = []
    for use_z in [False, True]:
        g, v = teachers.moments(w, teachers.design(3, GRID), use_z)
        initial.append(g/(np.sqrt(v)+1e-8))
    rates = np.cumsum([rate for _, rate in teachers.schedule(4, times[-1])])
    r = rates[np.array(times)//8-1, None]
    velocity = np.where(MASKS, initial[1], initial[0])
    line = start*(1-.001*r)+velocity[:, None]*r
    return paths, line


def mixed(state, x, y, arm, audit=False):
    net, opt, schedule = state
    opt.zero_grad(set_to_none=True)
    z = net[1](net[0](x[..., None])[1][0])
    params = tuple(net.parameters())
    for k in "NZ":
        subset = tuple(p for p, label in zip(params, arm) if label == k)
        if not subset:
            continue
        loss = torch.nn.functional.cross_entropy(z, y[k])
        grad = torch.autograd.grad(loss, subset, retain_graph=k == "N" and "Z" in arm)
        for p, g in zip(subset, grad):
            p.grad = g
    if audit:
        a, _, o = params
        row = torch.arange(len(x))
        gap = (z[row, y[arm[0]]]-z[row, y[arm[2]]]).mean()
        torch.testing.assert_close((o*o.grad).sum()-(a*a.grad).sum(), gap, atol=2e-6, rtol=2e-6)
    opt.step()
    schedule.step()


def train(job, times=TIMES, audit=False):
    seed, net = job
    rng = torch.Generator().manual_seed(seed+1000000)
    states = [training(deepcopy(net)) for _ in ARMS]
    if audit:
        stock = {k: training(deepcopy(net)) for k in "NZ"}
    saved = []
    for t in range(times[-1]):
        x = torch.randn(1024, 3, generator=rng)
        y = teachers.batch(x)
        for arm, state in zip(ARMS, states):
            mixed(state, x, y, arm, audit)
        if audit:
            for k, j in zip("NZ", (0, -1)):
                update(stock[k], x, y[k])
                np.testing.assert_array_equal(flat(stock[k][0]), flat(states[j][0]))
        if t+1 in times:
            saved.append([flat(state[0]) for state in states])
    out = np.stack(saved, 1)
    assert np.isfinite(out).all()
    return out


def check():
    for seed in (0, 1):
        result = train((seed, initialize(seed, SIZE)), (1, 128), True)
        weights = result[:, -1]
        exact = median.integrate(weights)
        rng = np.random.default_rng(860720+seed)
        delta = rng.normal(size=weights.shape)
        eps = 1e-6
        slope = (median.integrate(weights+eps*delta).score-median.integrate(weights-eps*delta).score)/(2*eps)
        np.testing.assert_allclose(slope, (delta*exact.gradient).sum(1), atol=1e-7, rtol=1e-6)
        scale = rng.uniform(.25, 4, size=(len(ARMS), 4))
        factor = np.stack([field.pack((s, s[:, None]/s, np.broadcast_to(1/s, (3, 4)))) for s in scale])
        changed = median.integrate(weights*factor)
        for v, ref in [(changed.preference, exact.preference), (changed.accuracy, exact.accuracy),
                       (changed.gradient*factor, exact.gradient)]:
            np.testing.assert_allclose(v, ref, rtol=0, atol=1e-12)
    print("Stock controls, bank balance, finite differences and positive hidden rescaling checked.")


def others(x):
    return (x.sum(0)-x)/(len(x)-1)


def report(starts, forecasts, actual):
    index = np.random.default_rng(860750).integers(len(starts), size=(20000, len(starts)))

    def interval(name, values, denom=None):
        a = values.reshape(len(starts), -1).mean(1)
        x = a[index].mean(1)
        point = a.mean()
        if denom is not None:
            b = denom.reshape(len(starts), -1).mean(1)
            x /= b[index].mean(1)
            point /= b.mean()
        lo, hi = np.quantile(x, [.025, .975])
        print(f"{name:40} {point: .6f} [{lo: .6f},{hi: .6f}]")

    def hit(x, y):
        return .5+.5*np.sign(x)*np.sign(y)

    paths, frozen = forecasts.swapaxes(0, 1)
    origin = median.integrate(starts)
    truth, pred, line = [median.integrate(w) for w in (actual, paths, frozen)]
    sign = 1.-2*Z
    r = sign[:, 1]
    mixed = slice(1, -1)
    aligned = [0, 7]
    opposed = [2, 5]
    velocity = frozen[:, :, 0]-starts[:, None]
    power = (origin.gradient[:, None]*velocity).sum(-1)
    size = Z.mean(1)
    mass = MASKS.mean(1)
    q = truth.preference
    print("Times", (0, *TIMES))
    print("Weights SHA256", sha256(np.ascontiguousarray(actual).tobytes()).hexdigest())
    print("Each 95% interval resamples starts, conditional on forecasts and leave-one-out controls.")
    print("Signed preference q by assignment and update, including initialization")
    for j, name in enumerate(ARMS):
        print(name, round(float(origin.preference.mean()), 6), *q[:, j].mean(0).round(6))

    def interpolate(y, fraction):
        return y[:, :1]*(1-fraction)+y[:, -1:]*fraction

    for t in (512, 1024, 2048, 4096):
        col = TIMES.index(t)
        y, f, b = (v.preference[:, :, col] for v in [truth, pred, line])
        raw = truth.score[:, :, col]
        amp = truth.absolute[:, :, col]
        acc = truth.accuracy[:, :, col]
        print("Time", t)
        print("arm q alpha N Z C q-forecast forecast-MAE field-sign R-sign")
        for j, k in enumerate(ARMS):
            print(k, *np.round([y[:, j].mean(), raw[:, j].mean(), *acc[:, j].mean(0),
                               f[:, j].mean(), abs(f[:, j]-y[:, j]).mean(),
                               hit(y[:, j], f[:, j]).mean(), hit(y[:, j], r[j]).mean()], 6))
        interval("q follows R, mixed", hit(y[:, mixed], r[mixed]))
        interval("q follows R against both others", hit(y[:, opposed], r[opposed]))
        interval("q signed by R, mixed", y[:, mixed]*r[mixed])
        gap = acc[:, :, 0]-acc[:, :, 1]
        interval("choice follows R, mixed", hit(gap[:, mixed], r[mixed]))
        interval("choice follows R against both others", hit(gap[:, opposed], r[opposed]))
        interval("absolute gap mixed/aligned", amp[:, mixed], amp[:, aligned])
        normalized = abs(raw)/amp
        interval("normalized score mixed/aligned", normalized[:, mixed], normalized[:, aligned])
        for key, estimate in [("majority", 1-2*size), ("parameter vote", 1-2*mass),
                              ("initial gradient action", power), ("line", b), ("field", f), ("LOO", others(y))]:
            interval("q sign "+key, hit(y, estimate)[:, mixed])
        for name, value in [("q", y), ("alpha", raw)]:
            interval(name+" mixed/aligned absolute", abs(value[:, mixed]), abs(value[:, aligned]))
            interval(name+" opposed/aligned absolute", abs(value[:, opposed]), abs(value[:, aligned]))
            for k, coeff in zip(("I", "R", "O", "IRO"), [*sign.T, sign.prod(1)]):
                interval(name+" effect "+k, value*coeff)
        error = abs(f-y)
        interval("field q MAE mixed", error[:, mixed])
        for key, ctrl in [("line", b), ("LOO", others(y)), ("majority interpolation", interpolate(y, size)),
                          ("parameter interpolation", interpolate(y, mass)), ("R alone", interpolate(y, Z[:, 1]*1.))]:
            interval(key+" MAE minus field", (abs(y-ctrl)-error)[:, mixed])
        dist = abs(pred.accuracy[:, :, col]-acc).sum(2)/2
        interval("field accuracy TV, mixed", dist[:, mixed])
        step = actual[:, :, col]-starts[:, None]
        est = paths[:, :, col]-starts[:, None]
        interval("cumulative signs, mixed", agree(step, est)[:, mixed])
        interval("cumulative signs, aligned", agree(step, est)[:, aligned])
        for j, name in enumerate("IRO"):
            a = np.flatnonzero(~Z[:, j])
            z = a+2**(2-j)
            direct = BANKS == j
            dq = y[:, z]-y[:, a]
            interval("flip "+name+" q changes sign", 1-hit(y[:, z], y[:, a]))
            interval("flip "+name+" q contrast sign", hit(dq, f[:, z]-f[:, a]))
            for key, select in [("direct", direct), ("indirect", ~direct)]:
                def delta(x):
                    return (x[:, z]-x[:, a])[:, :, select]
                target, forecast = delta(step), delta(est)
                score = agree(target, forecast)
                label = "flip "+name+" "+key
                interval(label+" sign", score)
                interval(label+" gain vs LOO", score-agree(target, others(target)))
                interval(label+" tie fraction", target == 0)
                interval(label+" mean abs", abs(target))
    print("Aligned onset, first of two consecutive checkpoints with q signed by teacher > .10")
    a = origin.preference[:, None, None]
    starts_q = np.broadcast_to(a, (len(starts), 2, 1))

    def first(x):
        signed = np.concatenate([starts_q, x.preference[:, aligned]], 2)*r[aligned, None]
        return onset(signed, (0, *TIMES), 4608)

    obs, guess, base = map(first, (truth, pred, line))
    typical = np.stack([np.median(np.delete(obs, j, axis=0), axis=0) for j in range(len(obs))])
    interval("onset field matches", obs == guess)
    for key, v in [("observed", obs), ("field", guess), ("line", base), ("LOO", typical)]:
        print(key, "matches N,Z", *(obs == v).sum(0), "censored", *(v == 4608).sum(0),
              "at start", *(v == 0).sum(0))
        if key != "observed":
            interval("onset MAE "+key, abs(obs-v))
            if key != "field":
                interval("onset MAE minus field "+key, abs(obs-v)-abs(obs-guess))


def header(forecasts):
    print("ARC CPU FP32 AdamW 1024 examples/step. Seeds", SEEDS, "data +1000000, bootstrap 20000 seed 860750.")
    print("N runner-up, Z disjoint alternative. Input, recurrent, readout in that order.")
    print("Forecast 256 Sobol pairs/block seed", GRID, "block 8, FP64. Frozen line uses first direction.")
    print("Forecasts", forecasts.shape, "SHA256", sha256(forecasts.tobytes()).hexdigest())


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
    jobs = [(s, initialize(s, SIZE)) for s in SEEDS]
    forecasts = np.array([predict(net) for _, net in jobs])
    header(forecasts)
    with ThreadPoolExecutor(2) as pool:
        actual = np.stack(list(pool.map(train, jobs)))
    report(np.stack([flat(net) for _, net in jobs]), forecasts, actual)
