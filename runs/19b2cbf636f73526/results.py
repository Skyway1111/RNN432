"""Prespecified estimands and paired-start inference. All changes are fractions."""
from functools import partial

import numpy as np

from archive import ARCHIVE, SEEDS, sha
from base import STOPS, digest
from score import (ACUTE, AC_METRICS, ARMSET, CHOICES, EFFECTS, EXTRA, INTER, MOTION,
                   MOVES, PREDICT, TIMES)
from train import ARMS, LIMITS
from velocity import METHODS, NAMES, PRED_COLS, VCOLS

ACTIONS = ("W","M","V","F")
TALPHA = [TIMES.index(t) for t in (1,2,4,8,16)]


def mean_square(x):
    return np.mean(x*x, axis=1)


def loo(x):
    return (x.sum(0)-x)/(len(x)-1)


def first(l):
    return np.argmax(np.column_stack([l[:,1:17] <= 0, np.ones(len(l),dtype=bool)]), axis=1)+1


def ratio(x,y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y!=0)


def cosine(x, a, b):
    return ratio(x, np.sqrt(a*b))


def f1(x,true,pred):
    return ratio(2*x, true+pred)


def f1diff(x,true,pred,y,other):
    return f1(x,true,pred)-f1(y,true,other)


def load():
    with np.load(ARCHIVE) as src:
        return dict(src)


class Report:
    def __init__(self, n, seed=1848000):
        rng = np.random.default_rng(seed)
        draw = rng.integers(n, size=(20000,n))
        draw += np.arange(len(draw))[:,None]*n
        self.weights = np.bincount(draw.ravel(), minlength=20000*n).reshape(-1,n)/n
        self.total = 0
        self.failed = []

    def estimate(self, *xs, f=lambda x:x):
        x = np.stack(xs, axis=1).astype(float)
        value = f(*x.mean(0))
        draws = f(*(self.weights @ x).T)
        good = draws[np.isfinite(draws)]
        lo, hi = np.percentile(good, (2.5,97.5)) if len(good) else (np.nan, np.nan)
        return value, lo, hi, len(draws)-len(good)

    def line(self, name, *xs, f=lambda x:x, gt=None, lt=None):
        value,lo,hi,absent = self.estimate(*xs, f=f)
        note = f" undefined={absent}" if absent else ""
        if gt is not None or lt is not None:
            passed = ((gt is None or lo>gt) and (lt is None or hi<lt) and not absent)
            self.total += 1
            if not passed:
                self.failed.append(name)
            note += " PASS" if passed else " MISS"
            if gt is not None:
                note += f" >{gt}"
            if lt is not None:
                note += f" <{lt}"
        print(f"{name:43} {value: .8f} [{lo: .8f}, {hi: .8f}]{note}")

    def summary(self):
        print("bounds", self.total, "passed", self.total-len(self.failed), "missed", self.failed)


class Data:
    def __init__(self, raw):
        self.x = raw
        self.n = len(raw["seed"])

    def ac(self, a, k):
        return self.x["score_acute"][:,ACUTE.index(a), AC_METRICS.index(k)]

    def eff(self, a, k, t=None):
        v = self.x["score_effects"][:,:,ARMSET.index(a),EFFECTS.index(k)]
        return v if t is None else v[:,TIMES.index(t)]

    def choice(self, a, method, key, t=None):
        v = self.x["score_pairs"][:,:,ACTIONS.index(a),PREDICT.index(method),CHOICES.index(key)]
        return v if t is None else v[:,TIMES.index(t)]

    def move(self, a, method, k):
        return self.x["score_motion"][:,ACTIONS.index(a),MOTION.index(method),:,MOVES.index(k)]

    def forecast(self, name):
        return self.x["pred_L_"+name]

    def vel(self, a, key):
        return self.x["vel_curves"][np.arange(self.n), self.x["vel_lag"],
                                     NAMES.index(a), VCOLS.index(key)]

    def vc(self, method, key):
        return self.x["vel_pair"][:,METHODS.index(method), PRED_COLS.index(key)]

    def inter(self, key, metric):
        return self.x["score_inter"][:,:,INTER.index(key), EXTRA.index(metric)]


def primary(d):
    r = Report(d.n)
    line, ac = r.line, d.ac
    print("Primary #1060, bounds pointwise 95%, no joint claim")
    line("P1 W alpha", d.eff("W","alpha",0), gt=.018)
    line("P1 A alpha", ac("A","alpha"), lt=-.025)
    line("P1 W changed", d.eff("W","chg",0), gt=.20)
    line("P1 C old errors recovered", ac("C","recoveredErr"), ac("A","errors"), f=ratio, gt=.75)
    line("P1 S-only removed", ac("A","kl")-ac("S","kl"), ac("A","kl"), f=ratio, gt=.65)
    line("P1 S-only advantage over natural S", ac("naturalS","kl")-ac("S","kl"), ac("A","kl"), f=ratio, gt=.30)
    change = lambda a: d.eff(a, "chg", 4)
    line("P2 M changes at +4", change("M"), gt=.003)
    line("P2 M / V changes", change("M"), change("V"), f=ratio, gt=3.)
    line("P2 W / M changes", change("W"), change("M"), f=ratio, gt=3.)
    line("P2 matched W changes", change("lW"), gt=.04)
    line("P2 matched M changes", change("lM"), gt=.002)
    for t,u,v in ((64,.12,.30),(256,.15,.20)):
        line(f"P2 W KL {t}/0", d.eff("W","kl",t), d.eff("W","kl",0), f=ratio, lt=u)
        line(f"P2 W distance² {t}/0", d.eff("W","norm2",t), d.eff("W","norm2",0), f=ratio, gt=v)
    l, half = d.x["score_L"][:,:,0], d.x["score_L"][:,:,1]
    h = d.forecast("H")
    e = mean_square((l-h)[:,1:17])
    line("P3 L H / zero MSE", e, mean_square(l[:,1:17]), f=ratio, lt=.40)
    line("P3 L H / K MSE", e, mean_square((l-d.forecast("K"))[:,1:17]), f=ratio, lt=.80)
    line("P3 first within one", abs(first(l)-first(h))<=1, gt=.60)
    line("P3 delay at half rate", first(half)-first(l), gt=.45)
    sign = lambda a, method: d.move(a, method, "sign")[:,1:17].mean(1)
    line("P3 W relative signs", sign("W","H"), gt=.76)
    line("P3 W above diagonal", sign("W","H")-sign("W","diagonal"), gt=.07)
    line("P3 M relative signs", sign("M","H"), gt=.75)
    q = lambda method,key: d.choice("W",method,key,4)
    args = [q("pop",k) for k in ("both","chg","guess")]
    line("P4 blind F1 +4", *args, f=f1, gt=.35)
    line("P4 F1 gain vs unchanged +4", *args, q("hold","both"),q("hold","guess"), f=f1diff, gt=.08)
    true = d.eff("W","alpha")[:,TALPHA]
    estimate = d.choice("W","pop","alpha")[:,TALPHA]
    mse = mean_square(true-estimate)
    line("P4 alpha MSE / zero", mse, mean_square(true), f=ratio, lt=.55)
    line("P4 alpha MSE / LOO curve", mse, mean_square(true-loo(true)), f=ratio, lt=1.)
    r.summary()
    return r


def extra_tests(d):
    print("Prospective secondary bounds")
    r = Report(d.n)
    r.line("R four maximum quadratic bound", d.x["pred_bounds"][:,0], lt=.65)
    r.summary()
    r = Report(d.n,1850500)
    l = lambda a: d.vel(a,"L")
    ch = lambda a: d.vel(a,"chg")
    r.line("Exchange L(W)", l("W"), lt=-.10)
    r.line("L(Q)-L(W)", l("Q")-l("W"), gt=.12)
    r.line("L(P)", l("P"), lt=-.12)
    r.line("L(W)-L(Q)-L(P)", l("W")-l("Q")-l("P"), gt=-.10, lt=.10)
    r.line("P changed", ch("P"), gt=.05)
    r.line("matched P L", l("matchP"), lt=-.09)
    r.line("matched P changed", ch("matchP"), gt=.04)
    r.line("G/P changed", ch("G"),ch("P"), f=ratio, lt=.5)
    r.line("L(scramble)-L(P)", l("scramble")-l("P"), gt=.08)
    r.line("Blind P,Z exact pair F1", *(d.vc("H", k) for k in ("both","true","guess")), f=f1, gt=.24)
    r.summary()
    return r
