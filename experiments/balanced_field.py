"""Does balancing the two leading positions improve forecasts of individual connections and mistakes?

Finding: research/findings/balanced.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

from az import field, utility
from az.zoo import initialize, flat, training, update
from experiments.formation import TIMES, agree, preflight
from experiments.reversal import advance, cases, outcomes

SEEDS = range(858000, 858064)
GRID = 858500
MASS = .30863
METHODS = ("P", "I", "S", "W", "B", "A", "P1", "F")
SIZE = 16, 10
ROWS = 90*TIMES[-1]


def sobol(n, d, seed):
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2((n-1).bit_length())[:n]


def inputs(method, seed=GRID):
    n = SIZE[1]
    if method in ("I", "A"):
        return np.random.default_rng(seed).normal(size=(ROWS, n))
    if method == "S":
        return ndtri(sobol(ROWS, n, seed))
    if method == "W":
        # Condition on the runner-up's position. The maximum is uniform among the others.
        z = np.stack([sobol(ROWS//n, n+3, seed+j) for j in range(n)], 1)
        b = np.arange(n)
        a = (z[:, :, n]*(n-1)).astype(int)
        a += a >= b
    else:
        a, b = np.where(~np.eye(n, dtype=bool))
        if method == "B":
            z = np.random.default_rng(seed).random((ROWS//len(a), len(a), n+2))
        elif method in ("P", "P1"):
            z = np.stack([sobol(ROWS//len(a), n+2, seed+j) for j in range(len(a))], 1)
        else:
            raise ValueError(method)
    m = z[..., -1]**(1/n)
    s = m*z[..., -2]**(1/(n-1))
    u = z[..., :n]*s[..., None]
    row, col = np.arange(len(z))[:, None], np.arange(z.shape[1])
    u[row, col, a] = m
    u[row, col, b] = s
    x = ndtri(u)
    assert (x.argmax(2) == a).all() and (x.argsort(2)[:, :, -2] == b).all()
    return x.reshape(ROWS, n)


def batches(method):
    step = 1 if method in ("P1", "A") else 2
    x = inputs(method).reshape(-1, 90*step, SIZE[1])
    signal = np.eye(SIZE[1])[x.argsort(2)[:, :, -2]]-1/SIZE[1]
    strength = (SIZE[1]*MASS-1)/(SIZE[1]-1)
    targets = [{"N": v, "K": strength*v} for v in signal]

    def design(n, index):
        return x[index], targets[index], None

    return step, design


def predict(starts, method):
    if method == "F":
        args = {}
    else:
        block, design = batches(method)
        args = dict(block=block, design=design, seed=0)
    labels = ("label",) if method == "F" else ("N",) if method in ("A", "P1") else ("N", "K")
    forecasts = []
    for s in starts:
        w = field.unpack(s, *SIZE)
        forecasts.append([field.forecast(w, key, TIMES, **args) for key in labels])
    result = np.array(forecasts)
    assert np.isfinite(result).all()
    return result


def check():
    preflight(SIZE)
    for method in METHODS[:-1]:
        step, design = batches(method)
        x, ys, ref = design(10, 0)
        if method in ("P", "B", "P1"):
            top = x.argsort(1)[:, -2:]
            assert np.unique(top, axis=0).shape[0] == 90
        for key in ys:
            model = initialize(1).double()
            _, h = model[0](torch.from_numpy(x[..., None]))
            loss = torch.nn.functional.cross_entropy(model[1](h[0]), torch.from_numpy(ys[key]+.1))
            loss.backward()
            g = -np.concatenate([p.grad.numpy().ravel() for p in model.parameters()])
            w = field.unpack(flat(model), *SIZE)
            pred, v = field.direction(w, (x, ys, ref), key)
            np.testing.assert_allclose(pred, g, atol=1e-13, rtol=0)
            np.testing.assert_array_equal(v, pred**2)
    print("All seven designs checked against PyTorch for both losses.")


def train(job, times=TIMES):
    seed, net = job
    states = [training(deepcopy(net)) for _ in range(3)]
    data, independent = [torch.Generator().manual_seed(seed+j*1000000) for j in (1, 2)]
    history = []
    for i in range(times[-1]):
        x = torch.randn(1024, 10, generator=data)
        other = torch.randn(1024, 10, generator=independent)
        y = x.argsort(1)[:, -2]
        smooth = torch.full_like(x, (1-MASS)/9)
        smooth.scatter_(1, y[:, None], MASS)
        update(states[0], x, y)
        update(states[1], x, smooth)
        update(states[2], other, other.argsort(1)[:, -2])
        if i+1 in times:
            history.append(np.stack([flat(state[0]) for state in states]))
    out = np.stack(history, 1)
    assert np.isfinite(out).all()
    return out


def paths(pred, actual):
    out = dict(zip("NKR", actual.swapaxes(0, 1)))
    for method, a in pred.items():
        for arm, p in zip("NK", a.swapaxes(0, 1)):
            out[method+arm] = p
    return out


def quartet(w, q):
    margin, ok = outcomes(w, q)
    a, b = q.mass
    weight = np.minimum(a, b)
    gain = margin.sum((0, 1))/2
    weighted = np.stack([gain, (margin > 0).all((0, 1)), ok.all((0, 1))]) @ weight/weight.sum()
    return *weighted, (a*b/(a+b)*gain).mean()


METRICS = ("accuracy", "utility", "gain", "pair", "joint", "force", "same", "wrong", "wrong_same")


def target(key):
    return "N" if key == "R" else key[-1]


def evaluate(rows, seed, count=8192):
    x = np.random.default_rng(seed).normal(size=(count, SIZE[1]))
    y = x.argsort(1)[:, -2]
    dy = np.eye(SIZE[1])[y]-utility.target(x)
    q = cases(9, 1, seed+1, count//2)
    h = np.zeros((count, SIZE[0]))
    shape = rows["N"].shape[:-1]
    out = {k: np.empty((*shape, len(METRICS))) for k in rows}
    for i in np.ndindex(shape):
        refs = {}
        for key, p in rows.items():
            w = field.unpack(p[i], *SIZE)
            z = advance(w, h, x) @ w.Wo.T
            choice = z.argmax(1)
            if key in ("N", "K"):
                refs[key] = choice
            ref = refs[target(key)]
            match, wrong = choice == ref, ref != y
            out[key][i] = ((choice == y).mean(), (z*dy).sum(1).mean(), *quartet(w, q),
                           match.mean(), match[wrong].mean(), (match & wrong).mean())
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def report(starts, rows, panels):
    idx = np.random.default_rng(858200).integers(len(starts), size=(20000, len(starts)))
    scores = {k: (panels[0][k]+panels[1][k])/2 for k in rows}

    def ci(name, values):
        lo, hi = np.quantile(values[idx].mean(1), [.025, .975])
        print(f"{name:36} {values.mean(): .6f} [{lo: .6f}, {hi: .6f}]")

    def other(x):
        return (x.sum(0)-x)/(len(x)-1)

    def cos(x, y):
        return (x*y).sum(-1)/np.linalg.norm(x, axis=-1)/np.linalg.norm(y, axis=-1)

    def move(k):
        return rows[k]-starts[:, None]

    def signs(k):
        return agree(move(k), move(target(k)))

    def recent(k):
        def change(key):
            return rows[key][:, -1]-rows[key][:, -2]

        return agree(change(k), change(target(k)))

    def metric(k, name, t=-1, source=scores):
        return source[k][:, t, METRICS.index(name)]

    def mae(k, name):
        return abs(metric(k, name)-metric(target(k), name))

    print("Times", TIMES)
    for label, find in [("Cumulative displacement signs", signs),
                        ("Choice agreement", lambda k: scores[k][:, :, METRICS.index("same")]),
                        ("Accuracy", lambda k: scores[k][:, :, 0])]:
        print(label)
        for k in rows:
            print(f"{k:4}", *find(k).mean(0).round(6))
    print("At 4096, same and wrong refer to target choice agreement, conditional on target error for wrong")
    print("method", *METRICS[:-1], "wrong_pooled recent_sign displacement_cosine accuracy_MAE")
    for k in rows:
        avg = scores[k][:, -1].mean(0)
        pooled = avg[-1]/(1-metric(target(k), "accuracy").mean())
        cosine = cos(move(k)[:, -1], move(target(k))[:, -1])
        print(f"{k:4}", *np.round([*avg[:-1], pooled, recent(k).mean(), cosine.mean(), mae(k, "accuracy").mean()], 6))

    print("95% pointwise, paired resampling of initializations, conditional on panels and forecast designs")
    ci("P choice N", metric("PN", "same"))
    ci("P choice on N mistakes", metric("PN", "wrong"))
    ci("P cumulative sign N", signs("PN")[:, -1])
    ci("P recent sign N", recent("PN"))
    for k in ["IN", "FN", "WN", "BN", "SN", "P1N", "AN", "R"]:
        ci("P minus "+k+" choice N", metric("PN", "same")-metric(k, "same"))
        ci("P minus "+k+" recent sign N", recent("PN")-recent(k))
    for arm in "NK":
        for name in ("accuracy", "utility", "gain", "force", "joint"):
            value = metric(arm, name)
            error = mae("P"+arm, name)
            ci(f"{arm} {name}", value)
            ci(f"P {arm} {name} MAE", error)
            ci(f"P-I {arm} {name} MAE", error-mae("I"+arm, name))
            ci(f"P-other {arm} {name} MAE", error-abs(value-other(value)))
    for label, sl in zip(("input", "recurrent", "readout"), (slice(16), slice(16, 272), slice(272, None))):
        ci("P "+label+" cumulative sign N", agree(move("PN")[:, -1, sl], move("N")[:, -1, sl]))
    print("K minus N contrasts")
    effect = rows["K"]-rows["N"]
    for method in METHODS[:5]:
        pred = rows[method+"K"]-rows[method+"N"]
        print(method, "contrast sign", *agree(pred, effect).mean(0).round(6))
        print(method, "contrast cosine", *cos(pred, effect).mean(0).round(6))
    for t in (2, 5):
        print("Time", TIMES[t])
        actual = effect[:, t]
        guess = (rows["PK"]-rows["PN"])[:, t]
        hit = agree(guess, actual)
        ci("P contrast sign", hit)
        ci("P contrast cosine", cos(guess, actual))
        for name, v in [("other", other(actual)), ("K", move("PK")[:, t]), ("-N", -move("PN")[:, t]),
                        ("I", (rows["IK"]-rows["IN"])[:, t])]:
            ci("sign, P minus "+name, hit-agree(v, actual))
        for name in ["accuracy", "utility", "gain", "joint"]:
            delta = metric("K", name, t)-metric("N", name, t)
            forecast = metric("PK", name, t)-metric("PN", name, t)
            err = abs(delta-forecast)
            ci(name+" effect", delta)
            ci(name+" forecast", forecast)
            ci(name+" MAE", err)
            ci(name+" MAE minus other", err-abs(delta-other(delta)))
            ci(name+" effect sign", (1+np.sign(delta)*np.sign(forecast))/2)
    print("Panel at 4096, N choice agreement P I F W B P1 A S R, P on wrong, K-N accuracy true forecast")
    for j, v in enumerate(panels):
        same = [metric(k, "same", source=v) for k in ("PN", "IN", "FN", "WN", "BN", "P1N", "AN", "SN", "R")]
        vals = [*same, metric("PN", "wrong", source=v),
                *(v[k+"K"][:, -1, 0]-v[k+"N"][:, -1, 0] for k in ("", "P"))]
        print(j, *np.round(np.mean(vals, axis=1), 6))


def header():
    print("ARC CPU AdamW FP32 B1024 seeds", SEEDS, "data +1M, repeat +2M. K true mass", MASS)
    print("FP64 design seed", GRID, "rows per forecast", ROWS, "except F 262144 seed 768990")
    print("PCG64 panels 858100 and 858110, 8192 iid, +1 for 4096 quartets. Bootstrap 20000 seed 858200.")


def fingerprint(method, pred):
    print(method, pred.shape, sha256(pred.tobytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    header()
    check()
    jobs = [(s, initialize(s)) for s in SEEDS]
    starts = np.stack([flat(net) for _, net in jobs])
    pred = {}
    for method in METHODS:
        pred[method] = predict(starts, method)
        fingerprint(method, pred[method])
    with ThreadPoolExecutor(2) as pool:
        rows = paths(pred, np.stack(list(pool.map(train, jobs))))
    report(starts, rows, [evaluate(rows, seed) for seed in (858100, 858110)])
