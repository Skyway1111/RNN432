"""Actual learning with identical future examples in every matched arm."""

import numpy as np
from base import CUT, T, read, seed
from flow import Point, batches, crossed, inverse, step

AUX = ("smooth", "gate", "sign", "project", "norm", "pred", "time", "blindSign",
       "gain", "sec", "fixedMasks", "altSmooth", "open")


def scaled(vector, target, p, project=False):
    a = (vector*p) @ target
    b = (vector*p) @ vector
    if b == 0:
        return 0.*vector
    c = a/b if project else np.copysign(np.sqrt(((target*p) @ target)/b), a)
    return c*vector


def intervention(name, a, b, y, u, ga, ua, predicted, sign, p, d, pred, t):
    """Gradient over and above ordinary learning under the baseline teacher U."""
    v = 1-u
    if name == "pred":
        return predicted[t]
    if name == "time":
        return predicted[T-1-t]
    if name == "blindSign":
        return predicted[t]*sign
    if name == "gain":
        return (pred["scales"][2+v]-pred["scales"][2+u])*(pred["h"] @ d)
    if name == "sec":
        f = pred["f"]
        y0 = pred["d"][0,0]
        k = f @ y0
        sec = np.where((k>0)[:,None], f, pred["h"] @ y0)
        z = sec*((sec @ d)/(sec @ y0))[:,None]
        return z[v]-z[u]
    if name == "fixedMasks":
        return b.back(b.p-y[v], a.open)-ua-b.back(b.p-y[u])
    j = y[u]-y[v]
    if name == "smooth":
        return b.back(j, a.open)-ua
    if name == "gate":
        return b.back(j)-b.back(j, a.open)
    if name == "altSmooth":
        return b.back(j)-a.back(j, b.open)
    r = b.back(j)-ua
    if name == "sign":
        return r*sign
    if name in ("project", "norm"):
        return scaled(b.back(b.p-y[u])-ga, r, p, name=="project")
    if name == "open":
        return scaled(predicted[t], r, p)
    raise ValueError(name)


def control(i, cut, pred, stream=2):
    sign = np.random.default_rng(seed(i, 4)).choice([-1., 1.], size=432)
    p = inverse(cut["A"][2], CUT)
    astate = np.stack([cut["A"]]*2)
    states = np.tile(cut["B"], (2, len(AUX), 1, 1))
    copy = np.stack([cut["A"], cut["B"]])
    wcopy = [copy[:,0].copy()]
    history = [states[:,:,0].copy()]
    extra = []
    for t, (x,y) in enumerate(batches(i, stream, T)):
        target = Point(cut["A"][0], x).p
        for j in range(2):
            b = Point(copy[j, 0], x)
            copy[j] = step(copy[j], b.back(b.p-target), t)
        wcopy.append(copy[:,0].copy())
        stats = []
        for u in (0,1):
            a = Point(astate[u,0], x)
            ga = a.back(a.p-y[u])
            ua = a.back(y[u]-y[1-u])
            dt = []
            for j, name in enumerate(AUX):
                state = states[u, j]
                b = Point(state[0], x)
                d = state[0]-astate[u, 0]
                edit = intervention(name, a, b, y, u, ga, ua, pred["edit"][u], sign, p, d, pred, t)
                new = step(state, b.back(b.p-y[u])+edit, t)
                change = new[0]-state[0]
                dt.append([edit @ edit, (p*edit) @ edit, change @ change])
                states[u,j] = new
            stats.append(dt)
            astate[u] = step(astate[u], ga, t)
        extra.append(stats)
        history.append(states[:,:,0].copy())
    return dict(aux=np.stack(history, axis=2), copy=np.stack(wcopy, axis=1), cost=np.stack(extra, axis=2))


def trial(i, stream=2):
    cut, pred = read("cut", i), read("pred", i)
    out = crossed(cut, batches(i, stream, 64), save_force=True)
    if stream == 2:
        fixed = crossed(cut, batches(i, stream, T), fixed=True)
        out.update(fixed=fixed["w"], **control(i, cut, pred))
    return out
