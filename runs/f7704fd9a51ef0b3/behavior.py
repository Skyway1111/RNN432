"""What the virtual learner computes. Calibrate only against separate development starts."""
from functools import lru_cache
import sys
import time
import numpy as np
from scipy.special import ndtr, softmax
from scipy.optimize import minimize

from paths import BASE, BIN, CUTS, IDX, ROOT, TMP, sha, budget
from weights import METHODS, fields, load

PANEL = 8192
FIT = 2048
CLOCK = 2048
DETECT = 2048
CAP = 63*BIN
TEMPS = (.05, .25, 1., 4.)
EYE = np.eye(10)


@lru_cache
def panel(mode):
    if mode == "eval":
        return np.concatenate([np.random.default_rng(BASE+k).standard_normal((PANEL//2, 10))
                               for k in (7001, 7002)])
    return np.random.default_rng(BASE+(7003 if mode == "fit" else 7004)).standard_normal(
        (FIT if mode == "fit" else CLOCK, 10))


def labels(x):
    return x.argsort(1)[:, -2]


def gain(x):
    b, a = x[:, :-1].argsort(1)[:, -2:].T
    row = np.arange(len(x))
    m, s = x[row, a], x[row, b]
    f = ((x[:, -1] > m)*1. - (x[:, -1] < s) + ndtr(s)-ndtr(-m))*.5
    return (EYE[a] - EYE[b])*f[:, None]


def forward(flat, x, inc=None):
    a, r, o = fields(flat.astype(float))
    h = np.zeros((len(x), 16))
    if inc is not None:
        error = np.zeros(16)
        scale = np.where(a > 0, a, 1)
    for t in range(10):
        h = np.maximum(0., h @ r.T + x[:, t:t+1]*a)
        if inc is not None:
            diff = h[:len(inc)]/scale - inc[:, t:t+1]
            error += (diff*diff).sum(0)
    z = h @ o.T
    if inc is None:
        return z
    c = np.argmin(np.where(a > 0, error, np.inf)) if (a > 0).any() else -1
    return z, c


def clock(acc):
    ok = acc >= .75
    runs = ok[:, :-2] & ok[:, 1:-1] & ok[:, 2:]
    return np.where(runs.any(1), (runs.argmax(1)+1)*BIN, CAP)


def measures(z):
    x = panel("eval")
    c = z.argmax(-1)
    g = gain(x)[np.arange(len(x)), c]
    return np.stack([(c == labels(x)).mean(-1), g.mean(-1)], axis=-1)


def observe(name, tag, test_clock=True):
    """Cache logits for scoring. Shared independent fit, clock and evaluation queries."""
    t = time.process_time()
    p = load(name, tag)
    modes = ["eval"] if name == "test" else (["fit", "eval"] if tag == "1" else ["fit"])
    for mode in modes:
        x = panel(mode)
        inc = None
        if mode == "eval":
            inc = np.diff(np.maximum.accumulate(x[:DETECT].clip(0), axis=1), axis=1, prepend=0)
        shape = (len(p), len(CUTS), len(x), 10)
        z = np.lib.format.open_memmap(TMP/f"{name}{tag}-{mode}.npy", "w+", "f4", shape)
        role = np.empty(shape[:2], dtype=int)
        for i, state in enumerate(p):
            for j, tick in enumerate(IDX):
                out = forward(state[tick, 0], x, inc)
                if inc is not None:
                    z[i, j], role[i,j] = out
                else:
                    z[i, j] = out
        if inc is not None:
            np.save(TMP/f"{name}{tag}-role.npy", role)
            np.save(TMP/f"{name}{tag}-ag.npy", measures(z))
        print(name, tag, mode, z.shape, sha(z), budget())
        del z
    if test_clock:
        x = panel("clock")
        y = labels(x)
        acc = np.empty(p.shape[:2])
        for i, state in enumerate(p):
            for j in range(len(state)):
                acc[i, j] = np.mean(forward(state[j, 0], x).argmax(1) == y)
        np.save(TMP/f"{name}{tag}-acc.npy", acc)
        print(name, tag, "clock hash", sha(acc))
    print(name, tag, "measurement CPU", round(time.process_time()-t, 4), budget())


def get(name, tag):
    return np.load(TMP/f"{name}-{tag}.npy", mmap_mode="r")


def calibrated_measures(k):
    def predict(x, xd, y):
        mu = xd.mean(0)
        scale = np.maximum(xd.std(0), 1e-9)
        q = (xd-mu)/scale
        beta = np.linalg.solve(q.T @ q + 6.*np.eye(q.shape[-1]), q.T @ (y-y.mean(0)))
        return y.mean(0)+(x-mu)/scale @ beta

    a = get("test"+k, "ag")
    g = get("dev1", "ag")
    z = get("dev"+k, "fit")
    x = panel("fit")
    c = z.argmax(-1)
    d = np.stack([(c==labels(x)).mean(-1), gain(x)[np.arange(len(x)), c].mean(-1)], -1)
    out = np.empty_like(a)
    for j in range(len(CUTS)):
        out[:, j] = predict(a[:, j], d[:, j], g[:, j])
    tc = clock(get("test"+k, "acc"))
    dc = clock(get("dev"+k, "acc"))
    true = clock(get("dev1", "acc"))
    tf = np.column_stack([tc, a[:, 2:5, 0]])
    df = np.column_stack([dc, d[:, 2:5, 0]])
    cp = predict(tf, df, true).clip(BIN, CAP)
    return out, cp


def own(z):
    yield EYE[z.argmax(-1)]
    for temp in TEMPS:
        yield softmax(z.astype(float)/temp, axis=-1)


def backgrounds(z, mode):
    """At fit time leave out the entire labelled development learner."""
    x = panel(mode)
    order = x.argsort(1)
    n = len(z) if mode == "fit" else 1
    shape = n, len(x), 10
    yield np.full(shape, .1)
    for k in (-2, -1, -3):
        yield np.broadcast_to(EYE[order[:, k]], shape)
    for a in own(z):
        if mode == "fit":
            yield (a.sum(0)-a)/(len(z)-1)
        else:
            yield a.mean(0, keepdims=True)


def optimum(features, y):
    f = np.stack([a.reshape(-1) for a in features], axis=1)
    n = y.size
    gram = (f.T @ f)/n
    lin = f.T @ EYE[y].reshape(-1)/n
    k = len(lin)
    result = minimize(lambda w: (.5*w @ gram @ w - w @ lin, gram @ w - lin),
                      np.full(k, 1/k), jac=True, method="SLSQP", bounds=[(0, 1)]*k,
                      constraints=[dict(type="eq", fun=lambda w: w.sum()-1,
                                        jac=lambda w: np.ones_like(w))],
                      options={"ftol": 1e-13, "maxiter": 500})
    assert result.success, result.message
    w = result.x.clip(0)
    return w/w.sum()


def law(k):
    start = time.process_time()
    zdev = get("dev1", "fit")
    zeval = get("dev1", "eval")
    n = 1 if k == "prior" else len(get("test"+k, "eval"))
    out = np.lib.format.open_memmap(TMP/f"law-{k}.npy", "w+", "f4", (n, len(CUTS), PANEL, 10))
    for j in range(len(CUTS)):
        z = zdev[:, j]
        features = list(backgrounds(z, "fit"))
        b = len(features)
        if k != "prior":
            features += list(own(get("dev"+k, "fit")[:, j]))
        coef = optimum(features, z.argmax(-1))
        print(k, CUTS[j], "mixture", coef.round(6))
        prior = sum(a*w for a, w in zip(backgrounds(zeval[:, j], "eval"), coef[:b]))
        for i in range(0, n, 8):
            mix = prior
            if k != "prior":
                zz = get("test"+k, "eval")[i:i+8, j]
                mix = prior + sum(a*w for a, w in zip(own(zz), coef[b:]))
            assert mix.min() >= 0 and np.max(abs(mix.sum(-1)-1)) < 1e-10
            out[i:i+8, j] = mix
    print(k, "law", sha(out), budget())
    if k != "prior":
        ag, tc = calibrated_measures(k)
        np.savez(TMP/f"cal-{k}.npz", ag=ag, clock=tc)
        print(k, "AG and clock", sha(ag), sha(tc))
    print(k, "law CPU", time.process_time()-start, budget())


def preflight():
    t = time.process_time()
    x = panel("eval")
    w = load("dev", 1)[0, -1, 0]
    inc = np.diff(np.maximum.accumulate(x[:DETECT].clip(0), axis=1), axis=1, prepend=0)
    z, c = forward(w, x, inc)
    a, r, o = fields(w.astype(float))
    h = np.zeros((16, len(x)))
    err = np.zeros(16)
    for k in range(10):
        h = np.maximum(a[:, None]*x[:, k] + r @ h, 0)
        err += np.square(h[:, :DETECT]/a[:, None]-inc[:, k]).sum(1)
    assert c == np.argmin(np.where(a>0, err, np.inf))
    np.testing.assert_allclose(z.T, o @ h, atol=1e-11)
    acc = np.zeros((3, 64))
    acc[0, 2:5] = .75
    acc[1, -3:] = .76
    acc[2, -2:] = 1.
    assert (clock(acc) == [3*BIN, 62*BIN, CAP]).all()
    zz = np.broadcast_to(z[:FIT], (3, FIT, 10))
    opt = optimum([*backgrounds(zz, "fit"), *own(zz)], zz.argmax(2))
    assert abs(1-opt.sum()) < 1.e-10
    s = time.process_time()
    for _ in range(64):
        forward(w, panel("clock")).argmax(1)
    print("64 clock checks CPU", time.process_time()-s, "forward/role/clock/law pass", budget())


if __name__ == "__main__":
    job = sys.argv[1]
    if job == "check":
        preflight()
    elif job == "law":
        for tag in (sys.argv[2:] or ["prior", *METHODS]):
            law(tag)
    else:
        for tag in sys.argv[2]:
            observe(job, tag)
