"""Score only after freezing all individual forecasts and collecting matched outcomes."""
from functools import lru_cache
import sys

import numpy as np
from scipy.special import log_softmax

from az import teachers
from base import AT, R, STOPS, read, write
from geometry import unpack
from train import ARMS, FACTORS, LIMITS, REPEAT

TIMES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
EFFECTS = ("alpha", "ceZ", "accN", "accZ", "kl", "chg", "fixed", "damaged", "wrong",
           "norm2", "dot0", "proj", "toOld", "toOldWrong", "stable", "stableBack", "wrongBoth",
           "stableWrong", "stableWrongBack", "initialWrong", "drift", "stockDrift")
ARMSET = ARMS + tuple("r"+a for a in REPEAT)
PREDICT = ("pop", "hold", "independent", "baseH", "baseK", "givenH", "givenK",
           "givenPop", "givenHold", "releaseH", "releaseK")
CHOICES = ("chg", "guess", "both", "new", "old", "wrong", "wrongBoth",
           "alpha", "baseAcc", "editAcc", "KLD", "actualAlpha")
SUBS = ("S", "D", "G", "U", "T", "B", "L")
ACUTE = ("A", "C", "reverse", "scramble", "S", "D", "G", "U") + tuple(
    tag+a for tag in ("natural", "equal") for a in SUBS)
AC_METRICS = ("alpha", "ceZ", "accN", "accZ", "kl", "chg", "recovered",
              "errors", "recoveredErr", "disagreeC", "length", "Cdisplacement")
MOTION = ("H", "K", "diagonal", "none", "ray", "pop", "independent")
MOVES = ("sign", "cosNum", "truth2", "pred2", "error2", "signRaw", "raw2", "rawError2")
INTER = ("M|W", "V|W", "M|WV", "V|WM", "MV|W", "W|MV", "W:M", "W:V", "M:V", "W:M:V")
EXTRA = ("delta2", "recurrent2", "L2", "Fisher", "kl", "chg", "sameAsZ")
PAIR = {"M|W": ("WM", "W"), "V|W": ("WV", "W"), "M|WV": ("F", "WV"),
        "V|WM": ("F", "WM"), "MV|W": ("F", "W"), "W|MV": ("F", "MV")}
CROSS = {"W:M": ("WM", "Z", "W", "M"), "W:V": ("WV", "Z", "W", "V"),
         "M:V": ("MV", "Z", "M", "V"), "W:M:V": ("F", "W", "M", "V", "Z", "WM", "WV", "MV")}


@lru_cache
def evaluation():
    x = np.concatenate([np.random.default_rng(s).standard_normal((4096, 10)) for s in (1847000, 1847001)])
    labels = teachers.labels(x)
    return x, labels["N"], labels["Z"], np.arange(len(x))


def logits(w):
    x = evaluation()[0]
    a, r, o = unpack(w.astype(float, copy=False))
    h = np.maximum(0, x[:, :1]*a)
    for j in range(1, 10):
        h = np.maximum(0, h @ r.T + x[:, j:j+1]*a)
    return h @ o.T


def alpha(u):
    _, n, z, rows = evaluation()
    return (u[rows, n]-u[rows, z]).mean()


def square(x):
    return (x*x).sum()


def weighted(p, u):
    return p*(u-(p*u).sum(1, keepdims=True))


class Ref:
    def __init__(self, u):
        self.u = u
        self.l = log_softmax(u, axis=1)
        self.p = np.exp(self.l)
        self.c = u.argmax(1)

    def kl(self, v):
        return (self.p*(self.l-log_softmax(v, axis=1))).sum()/len(v)

    def effect(self, v):
        _, n, z, rows = evaluation()
        d = self.l-log_softmax(v, axis=1)
        c = v.argmax(1)
        return (alpha(v-self.u), d[rows, z].mean(), (c == n).mean()-(self.c == n).mean(),
                (c == z).mean()-(self.c == z).mean(), (self.p*d).sum()/len(v), (c != self.c).mean())


def acute(cut, masks, pred):
    _, _, z, _ = evaluation()
    anchor = cut["Z"][0].astype(float)
    o = masks["O"]
    a = anchor.copy()
    a[o] = cut["N"][0, o]
    c = cut["C"][0].astype(float)
    y = c-a
    base = Ref(logits(anchor))
    change = logits(a).argmax(1) != base.c
    errors = change & (base.c != z)
    goal = logits(c).argmax(1)
    rows = dict(A=a, C=c, reverse=a-y, scramble=a+pred["flip"][0]*y)
    for key in ("S", "D", "G", "U"):
        rows[key] = cut[key][0].astype(float)
    length = np.linalg.norm(rows["S"]-a)
    for key in SUBS:
        ids = masks[key] if key in masks else pred[key]
        motion = np.zeros(432)
        motion[ids] = y[ids]
        rows["natural"+key] = a+motion
        rows["equal"+key] = a+motion*length/max(np.linalg.norm(motion), 1e-30)
    out = []
    for key in ACUTE:
        w = rows[key]
        v = logits(w)
        ans = v.argmax(1)
        back = ans == base.c
        out.append([*base.effect(v), (change & back).mean(), errors.mean(),
                    (errors & back).mean(), (ans != goal).mean(), np.linalg.norm(w-a),
                    np.linalg.norm(w-c)])
    return np.array(out)


def sign_score(a, b):
    return .5+.5*np.sign(a*b).mean(-1)


def motion(trial, rep, pred):
    out = np.zeros((4, len(MOTION), len(STOPS), len(MOVES)))
    for j, a in enumerate(("W", "M", "V", "F")):
        true = (trial[a].astype(float)-trial["Z"])[:, R]
        obs = true-true[0]
        for k, method in enumerate(MOTION):
            if method == "independent":
                d = rep[a].astype(float)-rep["Z"]
            elif method == "pop":
                pop = pred["pop_"+a]
                d = pop-pred["pop_Z"][:len(pop)]
            elif j < 2:
                d = pred["motion_"+method][j]
            elif a == "F":
                d = pred["motion_"+method].sum(0)
            else:
                continue
            n = len(d)
            raw = d[:, R]
            est = raw-true[0]
            v = obs[:n]
            out[j, k, :n] = np.stack([sign_score(v, est), (v*est).sum(1), (v*v).sum(1),
                                      (est*est).sum(1), ((v-est)**2).sum(1),
                                      sign_score(true[:n], raw), (true[:n]**2).sum(1),
                                      ((true[:n]-raw)**2).sum(1)], axis=1)
    return out


def effect(base, v, d, y, proj, old, initial):
    z = evaluation()[2]
    c = v.argmax(1)
    ok = c == z
    was = base.c == z
    back = c == old
    stable = initial & (base.c == old)
    return [*base.effect(v), (ok & ~was).mean(), (~ok & was).mean(),
            ((c != base.c) & ~was).mean(), square(d), d @ y, (proj*(v-base.u)).sum(),
            (initial & back).mean(), (initial & back & (old != z)).mean(),
            stable.mean(), (stable & back).mean(), (~ok & ~was & (c != base.c)).mean(),
            (stable & (old != z)).mean(), (stable & back & (old != z)).mean(),
            (initial & (old != z)).mean(), (old != c).mean(), (old != base.c).mean()]


def pair_stats(b, w, ub, uw):
    z = evaluation()[2]
    true = w.c != b.c
    wrong = true & (w.c != z)
    cb, cw = ub.argmax(1), uw.argmax(1)
    hit = true & (cw == w.c) & (cb == b.c)
    return [true.mean(), (cb != cw).mean(), hit.mean(), (true & (cw == w.c)).mean(),
            (true & (cb == b.c)).mean(), wrong.mean(), (wrong & hit).mean(),
            alpha(uw-ub), (cb == b.c).mean(), (cw == w.c).mean(), Ref(ub).kl(uw), alpha(w.u-b.u)]


def predict_pairs(a, i, primary, repeat, pred):
    b, w = primary["Z"], primary[a]
    z = pred["pop_Z"][i]
    other = pred["pop_"+a][i]
    pz, pw = logits(z), logits(other)
    zb = primary["Z0"]
    y = pred["pop_"+a][0]-pred["pop_Z"][0]
    pairs = {"pop": (pz, pw), "hold": (zb.u, primary[a+"0"].u),
             "independent": (repeat["Z"], repeat[a]),
             "givenPop": (b.u, logits(primary["baseW"]+other-z)),
             "givenHold": (b.u, logits(primary["baseW"]+y))}
    if a in ("W", "M"):
        for name in ("H", "K"):
            d = pred["motion_"+name][int(a == "M"), i]
            pairs["base"+name] = (pz, logits(z+d))
            pairs["given"+name] = (b.u, logits(primary["baseW"]+d))
            pairs["release"+name] = (zb.u, logits(pred["pop_Z"][0]+d))
    return np.stack([pair_stats(b, w, *pairs[k]) if k in pairs else np.zeros(len(CHOICES))
                     for k in PREDICT])


def interactions(i, trial, u, base):
    out = []
    for key in INTER:
        if key in PAIR:
            a, b = PAIR[key]
            v = trial[a][i].astype(float)-trial[b][i]
            dv = u[a]-u[b]
            ref = Ref(u[b])
            extra = [ref.kl(u[a]), (ref.c != u[a].argmax(1)).mean(),
                     ((base.c == u[a].argmax(1)) & (ref.c != base.c)).mean()]
        else:
            names = CROSS[key]
            signs = [1]*(len(names)//2)+[-1]*(len(names)//2)
            v = sum(q*trial[a][i].astype(float) for q, a in zip(signs, names))
            dv = sum(q*u[a] for q, a in zip(signs, names))
            extra = [0., 0., 0.]
        out.append([square(v), square(v[R]), square(dv-dv.mean(1, keepdims=True))/len(dv),
                    (dv*weighted(base.p, dv)).sum()/len(dv), *extra])
    return np.array(out)


def score(cut, masks, pred, trial, rep):
    z0 = Ref(logits(cut["Z"][0]))
    w0 = Ref(logits(trial["W"][0]))
    initial = z0.c != w0.c
    y = trial["W"][0].astype(float)-trial["Z"][0]
    dy = w0.u-z0.u
    proj = weighted(z0.p, dy)
    energy = (proj*dy).sum()
    proj /= energy
    out = dict(acute=acute(cut, masks, pred), motion=motion(trial, rep, pred),
               length=trial["steps"], energy=energy/len(dy))
    effects = np.zeros((len(TIMES), len(ARMSET), len(EFFECTS)))
    pairs = np.zeros((len(TIMES), 4, len(PREDICT), len(CHOICES)))
    inter = np.zeros((len(TIMES), len(INTER), len(EXTRA)))
    L = np.zeros((len(STOPS), 3))
    for i, t in enumerate(STOPS):
        z = logits(trial["Z"][i])
        w = logits(trial["W"][i])
        L[i, 0] = (proj*(w-z)).sum()
        if t <= LIMITS["hW"]:
            hz, hw = logits(trial["hZ"][i]), logits(trial["hW"][i])
            L[i, 1] = (proj*(hw-hz)).sum()
        rz, rw = logits(rep["Z"][i]), logits(rep["W"][i])
        L[i, 2] = (proj*(rw-rz)).sum()
        if t not in TIMES:
            continue
        ti = TIMES.index(t)
        b = Ref(z)
        u = {"Z": z, "W": w, "rZ": rz, "rW": rw}
        if t <= LIMITS["hW"]:
            u.update(hW=hw, hZ=hz)
        for a in ARMS:
            if t <= LIMITS[a] and a not in u:
                u[a] = logits(trial[a][i])
        for a in REPEAT:
            if "r"+a not in u:
                u["r"+a] = logits(rep[a][i])
        refs = {"Z": b, "rZ": Ref(rz)}
        if t <= LIMITS["hW"]:
            refs["hZ"] = Ref(hz)
        for j, a in enumerate(ARMSET):
            if a not in u:
                continue
            ref = "rZ" if a.startswith("r") and not a.startswith("rev") else "hZ" if a.startswith("h") else "Z"
            data = rep if ref == "rZ" else trial
            d = data[a[-1] if ref == "rZ" else a][i].astype(float)-data["Z" if ref == "rZ" else ref][i]
            effects[ti, j] = effect(refs[ref], u[a], d, y, proj, z0.c, initial)
        inter[ti] = interactions(i, trial, u, b)
        for j, a in enumerate(("W", "M", "V", "F")):
            if t > 16 and a != "W":
                continue
            primary = {"Z": b, a: Ref(u[a]), "Z0": z0, a+"0": w0 if a in ("W", "F") else z0,
                       "baseW": trial["Z"][i].astype(float)}
            pairs[ti, j] = predict_pairs(a, i, primary, {"Z": rz, a: u["r"+a]}, pred)
    np.testing.assert_allclose(L[0], 1., atol=1e-12)
    np.testing.assert_allclose(effects[:, ARMSET.index("W"), EFFECTS.index("proj")],
                               L[[AT[t] for t in TIMES], 0], atol=1e-12)
    return dict(**out, effects=effects, pairs=pairs, inter=inter, L=L)


if __name__ == "__main__":
    for seed in range(*map(int, sys.argv[1:])):
        write("score", seed, **score(*(read(k, seed) for k in ("cut", "mask", "pred", "trial", "repeat"))))
