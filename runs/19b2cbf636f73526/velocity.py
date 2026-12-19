"""Is there an aftereffect in momentum when the original logit displacement crosses zero?"""
from copy import deepcopy
from functools import lru_cache
import sys

import numpy as np

from az import teachers, zoo
from base import AT, POST, RELEASE, batch, install, pack, read, restore, rng, stream_seed, views, write
from forecast import evolve, orient, predict_delta
from geometry import metric, unpack
from train import gifts

NAMES = ("Z", "W", "Q", "P", "G", "mirror", "scramble", "matchP", "matchQ")
VCOLS = ("L", "chg", "alpha", "KL", "accZ", "accN", "restoreErr", "disagreeW")
METHODS = ("H", "K", "none", "ray", "givenH", "givenNone", "releaseH", "independent")
PRED_COLS = ("true", "guess", "both", "new", "wrong", "wrongBoth")


def closest(curve):
    hit = np.flatnonzero(curve[1:13] <= 0)
    if not len(hit):
        return 1+abs(curve[1:13]).argmin()
    j = hit[0]+1
    return j-1 if j > 1 and abs(curve[j-1]) <= abs(curve[j]) else j


def plan(cut, masks, pred):
    z, f = (u.astype(float) for u in gifts(cut, masks))
    y = f[0]-z[0]
    p, h, k, _ = metric(z, RELEASE, POST, 1844003)
    g = (h @ y)/(y @ h @ y)
    tau = closest(pred["L_H"])
    pre = pred["motion_H"][0]
    eta = POST[tau-1]
    dm = ((1-.001*eta)*pre[tau-1]-pre[tau])/(eta*p)
    x = np.stack([np.zeros_like(dm), dm])[None]
    scale = y @ h @ y / np.sum(y*y/p)
    paths = np.stack([predict_delta(m, p, x, POST[tau:tau+8])[0]
                      for m in (h, k, np.array(0.), scale/p)])
    l = paths @ g
    lag = l[0, 1:].argmin()+1
    end = tau+lag
    stock = pred["pop_Z"][AT[end]] if end in AT else evolve(z, end, True)[-1]
    advance = np.stack([pre[tau], dm])[None]
    expected = predict_delta(h, p, advance, POST[tau:tau+8])[0] @ g
    fixed = []
    for j in range(1, 13):
        step = POST[j-1]
        w = ((1-.001*step)*pre[j-1]-pre[j])/(step*p)
        x[0, 1] = w
        fixed.append(predict_delta(h, p, x, POST[j:j+8])[0] @ g)
    return dict(tau=tau, lag=lag, l=l, impulse=paths[:,lag], base=stock, dm=dm,
                expected=expected, fixed=fixed, origin=pred["L_H"][tau])


def length_match(st, previous, length):
    arrays = views(st)
    move = np.concatenate(arrays).astype(float)-previous
    target = previous+move*(length/np.linalg.norm(move))
    for old, new in zip(arrays, np.split(target, [16, 272])):
        old[:] = new
    measured = np.linalg.norm(np.concatenate(arrays)-previous)
    return abs(measured/length-1)


def trial(seed, cut, masks, pred, design, independent=False):
    tau = int(design["tau"])
    lag = int(design["lag"])
    z, f = gifts(cut, masks)
    names = ("Z", "W", "P") if independent else NAMES
    stream = rng(stream_seed(seed, 12000 if independent else 9000))
    model = {"Z":restore(seed, z, RELEASE)}
    model["W"] = deepcopy(model["Z"])
    start = z.copy()
    start[0] = f[0]
    install(model["W"], start)
    for t in range(tau):
        x, y = batch(stream)
        for st in model.values():
            zoo.update(st, x, y["Z"])
    b = pack(model["Z"])
    w = pack(model["W"])
    dm = w[1].astype(float)-b[1]
    init = {"Z":b, "W":w}
    out = dict(moment=dm)
    if not independent:
        p, h, _, _ = metric(cut["Z"], RELEASE, POST, 1844003)
        u = dm*p
        signs = orient(np.random.default_rng(1851000+seed%1000), h, u)
        alt = signs*u
        out["fit"] = np.array([alt @ h @ alt/(u @ h @ u), alt @ h @ u/(u @ h @ u)])
        out["signs"] = signs
    for name in names[2:]:
        state = (w if name in ("Q", "matchQ") else b).copy()
        if name in ("Q", "matchQ"):
            state[1] = b[1]
        elif name in ("P", "matchP"):
            state[1] = w[1]
        elif name == "G":
            state[2] = w[2]
        else:
            state[1] = b[1]+dm*(-1 if name == "mirror" else signs)
        model[name] = deepcopy(model["Z"])
        install(model[name], state)
        init[name] = state
    hist = {name:[init[name][0]] for name in names}
    mismatch = 0.
    for j in range(1, 9):
        x,y = batch(stream)
        for name, st in model.items():
            assert st[1].param_groups[0]["lr"] == POST[tau+j-1]
            zoo.update(st, x, y["Z"])
            if name.startswith("match"):
                ref = hist["Z" if name == "matchP" else "W"]
                length = np.linalg.norm(ref[-1].astype(float)-ref[-2])
                mismatch = max(mismatch, length_match(st, hist[name][-1].astype(float), length))
            hist[name].append(np.concatenate(views(st)))
    assert mismatch < .001
    out.update({k: np.stack(v) for k,v in hist.items()})
    out["mismatch"] = mismatch
    return out


@lru_cache
def panel():
    x = np.vstack([np.random.default_rng(s).standard_normal((4096,10)) for s in (1850000,1850001)])
    y = teachers.labels(x)
    return x, y["N"], y["Z"]


def logits(w):
    x = panel()[0]
    a,r,o = unpack(w.astype(float))
    h = np.zeros((len(x),16))
    for one in x.T:
        h = np.maximum(h @ r.T+one[:,None]*a, 0)
    return h @ o.T


def scores(cut, masks, pred, plan, observed, repeat):
    from scipy.special import log_softmax
    _, n, z = panel()
    ix = np.arange(len(n))
    b, f = gifts(cut, masks)
    l0 = logits(b[0])
    p0 = np.exp(log_softmax(l0, axis=1))
    v = logits(f[0])-l0
    a = p0*(v-(p0*v).sum(1, keepdims=True))
    a /= (a*v).sum()
    lag = int(plan["lag"])
    out = np.zeros((9, len(NAMES), len(VCOLS)))
    d = np.zeros((9, 4))
    for j in range(9):
        base = logits(observed["Z"][j])
        u = logits(observed["W"][j])
        lb = log_softmax(base, axis=1)
        cb, cw = base.argmax(1), u.argmax(1)
        for k, name in enumerate(NAMES):
            if name not in ("Z", "W", "P", "Q") and j not in (lag, 1):
                continue
            b1 = logits(observed[name][j])
            delta = b1-base
            c = b1.argmax(1)
            out[j,k] = [(delta*a).sum(), (c!=cb).mean(), (delta[ix,n]-delta[ix,z]).mean(),
                        (np.exp(lb)*(lb-log_softmax(b1,axis=1))).sum()/len(n),
                        (c==z).mean()-(cb==z).mean(), (c==n).mean()-(cb==n).mean(),
                        ((cb!=cw)&(cb!=z)&(c==cb)).mean(), (c!=cw).mean()]
        if j == lag:
            c0 = cb
            c1 = logits(observed["P"][j]).argmax(1)
        impulse = observed["P"][j].astype(float)-observed["Z"][j]
        direct = observed["W"][j].astype(float)-observed["Q"][j]
        d[j] = np.sum(impulse**2), np.sum(direct**2), impulse @ direct, np.sum((impulse-direct)**2)
    forecast = []
    actual = c0 != c1
    wrong = actual & (c1!=z)
    for k, name in enumerate(METHODS):
        if name == "independent":
            v0, v1 = [repeat[key][lag] for key in ("Z","P")]
        else:
            delta = plan["impulse"][k if k < 4 else 2 if name == "givenNone" else 0]
            v0 = plan["base"] if k < 4 else b[0] if name == "releaseH" else observed["Z"][lag]
            v1 = v0+delta
        cb, cw = logits(v0).argmax(1), logits(v1).argmax(1)
        both = (cb==c0) & (cw==c1) & actual
        forecast.append([actual.mean(), (cb!=cw).mean(), both.mean(), (actual & (cw==c1)).mean(),
                         wrong.mean(), (both & wrong).mean()])
    m = observed["moment"]
    est = plan["dm"]
    v = observed["Z"][1].astype(float)
    norms = [np.linalg.norm(observed[k][1]-v) for k in ("P", "mirror", "scramble", "matchP")]
    return dict(curves=out, pair=np.array(forecast), d=d, fit=observed["fit"],
                mismatch=observed["mismatch"], norms=norms, moment=[m@m, est@est, est@m])


if __name__ == "__main__":
    job = sys.argv[1]
    for seed in range(*map(int, sys.argv[2:])):
        args = tuple(read(k, seed) for k in ("cut","mask","pred"))
        if job == "plan":
            write("velocity", seed, **plan(*args))
            continue
        spec = read("velocity", seed)
        if job == "trial":
            write("exchange", seed, **trial(seed, *args, spec))
            write("exchange2", seed, **trial(seed, *args, spec, True))
        elif job == "score":
            write("exchangeScore", seed, **scores(*args, spec, read("exchange", seed),
                                                  read("exchange2", seed)))
        else:
            raise ValueError(job)
