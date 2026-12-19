"""Which connections form under a hard target with no correct labels?

Finding: research/findings/teachers.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256

import numpy as np
import torch

from az import field, median, teachers
from az.zoo import initialize, flat, training, update
from experiments.formation import agree
from experiments.reversal import advance

SEEDS = range(929000, 929032)
SIZES = ((4, 3), (16, 10))
END = {3: 8192, 10: 12288}


def steps(n):
    stop = END[n]
    return sorted({128, 256, 512, 768, 1024, 1536, 2048, 3072, *range(4096, stop+1, 1024),
                   stop-4096+128, stop-4096+512})


def keys(n):
    return [("N", 0)]+[(k, t) for t in steps(n) for k in ("NZCUB" if t > END[n]-4096 else "NZC")]


def train(job, stop=None):
    seed, net = job
    n = net[1].out_features
    rng = torch.Generator().manual_seed(seed+1000000)
    states = {k: training(deepcopy(net)) for k in "NZC"}
    saved = [flat(net)]
    checkpoints = set(steps(n))
    for t in range(stop or END[n]):
        if t == END[n]-4096:
            states.update({k: deepcopy(states["Z"]) for k in "UB"})
        x = torch.randn(1024, n, generator=rng)
        y = teachers.batch(x)
        y.update(U=y["N"], B=y["C"])
        for k, state in states.items():
            update(state, x, y[k])
        if t+1 in checkpoints:
            saved.extend(flat(s[0]) for s in states.values())
    assert len(saved) == sum(t <= (stop or END[n]) for _, t in keys(n))
    out = np.stack(saved)
    assert np.isfinite(out).all()
    return out


def predict(net):
    d, n = net[0].hidden_size, net[1].out_features
    w = field.unpack(flat(net), d, n)
    path, initial = [], []
    for use_z in (False, True):
        path.append(teachers.forecast(w, steps(n), use_z))
        g, v = teachers.moments(w, teachers.design(n, 929500), use_z)
        initial.append(g/(np.sqrt(v)+1e-8))
    return np.stack(path), np.stack(initial)


def onset(q, times, missing):
    ok = q > .1
    return np.where(ok[..., :-1] & ok[..., 1:], times[:-1], missing).min(-1)


def timing(start, observed, forecast, initial):
    times = [0, *steps(3)]
    spans, rates = np.cumsum(list(teachers.schedule(4, END[3])), axis=0).T
    distance = rates[np.searchsorted(spans, times[1:]), None]
    line = start[:, None]*(1-.001*distance)+initial[:, 1:2]*distance
    paths = np.stack([observed, forecast[:, 1], line])
    origin = np.broadcast_to(start[:, None], (len(paths), len(start), 1, 32))
    q = median.integrate(np.concatenate([origin, paths], axis=2)).preference
    actual, guess, frozen = onset(-q, times, 9216)
    others = np.array([np.median(np.delete(actual, i)) for i in range(len(actual))])
    print("Gaussian Z preference > .10 twice. First checkpoint. Censored at 9216.")
    print("times", times)
    for name, values in [("observed", actual), ("forecast", guess), ("line", frozen),
                         ("constant 768", np.full_like(guess, 768)), ("other median", others)]:
        print(name, "hits", sum(values == actual), "MAE", abs(values-actual).mean(),
              "missing", sum(values == 9216), "at start", sum(values == 0))
    print("Preference MAE", *abs(q[0]-q[1]).mean(0).round(6))


def panel(d, n, models, seed):
    x = np.random.default_rng(seed).normal(size=(16384, n))
    y = teachers.labels(x)
    u, ref = teachers.quartet(np.random.default_rng(seed+100).normal(size=(4096, n)))
    row = np.arange(len(x))

    def forward(p, a):
        w = field.unpack(p, d, n)
        return advance(w, np.zeros((len(a), d)), a) @ w.Wo.T

    out, choices, sign = {}, {}, {}
    for k, weights in models.items():
        choices[k] = c = np.stack([forward(p, x).argmax(1) for p in weights])
        for target in "NZC":
            out[k+"."+target] = (c == y[target]).mean(1)
        gaps, complete = [], []
        for p in weights:
            z = forward(p, u)
            gaps.append((z[row, ref["N"]]-z[row, ref["Z"]]).reshape(4, -1))
            strict = (z == z.max(1, keepdims=True)).sum(1) == 1
            complete.append(((z.argmax(1) == ref["Z"]) & strict).reshape(4, -1).all(0).mean())
        sign[k] = np.sign(gaps)
        out[k+".q"] = sign[k].mean((1, 2))
        out[k+".alpha"] = np.mean(gaps, axis=(1, 2))
        out[k+".strictZ"] = np.array(complete)
    bad = choices["N"] != y["N"]
    for k in "ZC":
        same = choices["N"] == choices[k]
        out["same"+k] = same.mean(1)
        out["error"+k] = (same & bad).sum(1)/bad.sum(1)
    for a, b in (("N", "Z"), ("Z", "N")):
        actual = sign[a].reshape(len(bad), -1)
        other = actual.sum(0)-actual
        for key, v in [("field", sign["f"+a]), ("swapped", sign["f"+b]), ("others", other)]:
            out[a+"."+key] = agree(actual, v.reshape(actual.shape))
    return out


def report(size, actual, forecast, initial):
    d, n = size
    start = actual[:, 0]
    idx = np.random.default_rng(929400).integers(len(start), size=(20000, len(start)))

    def interval(name, v):
        lo, hi = np.quantile(v[idx].mean(1), [.025, .975])
        print(f"{name:36} {v.mean(): .6f} [{lo: .6f},{hi: .6f}]")

    def weights(k, t):
        return actual[:, keys(n).index((k, t))]

    if n == 3:
        timing(start, np.stack([weights("Z", t) for t in steps(n)], 1), forecast, initial)
    print("Paired start bootstrap, pointwise 95% conditional on both evaluation panels")
    for t in [512, 4096, END[n]]:
        print("size", size, "time", t)
        arms = "NZCUB" if t == END[n] else "NZC"
        m = {k: weights(k, t) for k in arms}
        m.update({"f"+k: forecast[:, j, steps(n).index(t)] for j, k in enumerate("NZ")})
        panels = [panel(d, n, m, seed+n) for seed in [929100, 929120]]
        s = {k: (panels[0][k]+panels[1][k])/2 for k in panels[0]}
        nz, nc = [agree(m["N"]-start, m[k]-start) for k in "ZC"]
        interval("NZ displacement sign", nz)
        interval("NC displacement sign", nc)
        interval("NZ minus NC displacement sign", nz-nc)
        for k in ["sameZ", "sameC", "errorZ", "errorC"]:
            interval(k, s[k])
        interval("sameZ minus sameC", s["sameZ"]-s["sameC"])
        for k in ["field", "swapped", "others"]:
            interval("pair signs "+k, (s["N."+k]+s["Z."+k])/2)
        obs = m["Z"]-m["N"]
        others = (obs.sum(0)-obs)/(len(obs)-1)
        for k, p in [("field", m["fZ"]-m["fN"]), ("line", initial[:, 1]-initial[:, 0]),
                     ("others", others)]:
            interval("Z-N displacement sign "+k, agree(p, obs))
        print("model choiceN choiceZ choiceC q alpha strictZ")
        for k in m:
            print(k, *np.round([s[k+"."+j].mean() for j in ("N", "Z", "C", "q", "alpha", "strictZ")], 6))
        interval("Z own minus native", s["Z.Z"]-s["Z.N"])
        interval("C minus Z on Z", s["C.Z"]-s["Z.Z"])
        for k in "NZC":
            interval(k+" q", s[k+".q"])
        if "U" in m:
            interval("switch N minus stay Z on N", s["U.N"]-s["Z.N"])
            interval("switch N minus switch C on N", s["U.N"]-s["B.N"])
        for a in panels:
            print("panel sameZ sameC Z.N Z.Z Z.q", *np.round([a[k].mean() for k in
                                                          ("sameZ", "sameC", "Z.N", "Z.Z", "Z.q")], 6))


def header():
    print("CPU ARC AdamW FP32 batch 1024 seeds", SEEDS, "data +1000000")
    print("Forecast Sobol seed 929500+block. PCG64 929100+n iid, 929200+n quartets, repeat +20.")
    print("16384 iid and 4096 quartets per panel. Bootstrap PCG64 929400, 20000 resamples.")
    print("N runner-up, Z calibrated extreme, C remaining extreme, U Z to N, B Z to C, f forecast.")


def fingerprint(n, forecast, initial):
    print("n", n, "forecast SHA256", sha256(forecast.tobytes()+initial.tobytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    header()
    for size in SIZES:
        jobs = [(s, initialize(s, size)) for s in SEEDS]
        forecast, initial = map(np.stack, zip(*(predict(net) for _, net in jobs)))
        fingerprint(size[1], forecast, initial)
        with ThreadPoolExecutor(2) as pool:
            actual = np.stack(list(pool.map(train, jobs)))
        report(size, actual, forecast, initial)
