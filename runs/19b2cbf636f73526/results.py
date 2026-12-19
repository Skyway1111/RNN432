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


def values(label, *xs):
    print(label, *(f"{float(v):.7f}" for v in xs))


def rows(label, data, keys):
    print(label, *keys)
    for k,v in data.items():
        values(k, *np.asarray(v).mean(0))


def describe(d):
    x = d.x
    print("Evaluation inputs", 8192*d.n, "starts", d.n)
    print("Max clipped eigenvalues fork, release H K", x["mask_stats"][:,:,0].max(0),
          x["pred_stats"][:,:,0].max(0))
    print("Max eta eigenvalues at fork,release",x["mask_stats"][:,:,1].max(0),x["pred_stats"][:,:,1].max(0))
    print("All conditional rates use sums across starts unless stated. Means below over seeds.")
    seeds = np.arange(d.n)
    o = x["mask_O"]
    measured = x["cut_Z"][:,0].astype(float)-x["cut_N"][:,0]
    hit = .5+.5*np.sign(measured*x["mask_d"])
    values("All R direction, O direction, O opposed", hit[:,16:272].mean(), hit[seeds[:,None],o].mean(),
           ((x["mask_d"]*x["mask_g"].mean(1))[seeds[:,None],o]>0).mean())
    values("Disjoint S,D overlap", np.mean([len(np.intersect1d(a,b)) for a,b in zip(x["mask_S"],x["mask_D"])]))
    q = x["score_length"]
    print("label, mean step totals raw actual difference, max relative matching error, first actual step and difference")
    for j,a in enumerate(ARMS):
        values(a,*q[:,j,:3].mean(0),q[:,j,3].max(), *q[:,j,4:].mean(0))
    print("Sign scrambling: H energy ratio, alignment in H, Euclidean alignment, moved count, reversed nonzero count")
    for k,a in enumerate(("y","Pdm")):
        values(a,*x["pred_fit"][:,k].mean(0))
        values(a+" ratios 5% 50% 95%",*np.quantile(x["pred_fit"][:,k,0],[.05,.5,.95]))
    zero = x["cut_Z"].astype(float)
    change = x["cut_C"].astype(float)-zero
    for i,o_i in enumerate(o):
        change[i,:,o_i] = 0
    p = x["pred_p"]
    step = .9*change[:,1]*p
    p2 = 1/(np.sqrt((zero[:,2]+change[:,2])/(1-.999**4160))+1e-8)
    values("W, M, V RMS vector norms, P log-change coordinate RMS",
           *np.sqrt((change**2).sum(2).mean(0)),np.sqrt((np.log(p2/p)**2).mean()))
    rows("Acute relative to Z(0)",{a:x["score_acute"][:,i] for i,a in enumerate(ACUTE)}, AC_METRICS)


def acute_details(d,r):
    ac = d.ac
    print("Acute and concentration checks")
    for name in ("A","C","reverse","scramble","S","D","G","U","naturalS","naturalT","naturalB","equalS","equalT"):
        for k in (("alpha","ceZ","accN","accZ","chg") if name in ("A","C") else ()):
            r.line(name+" "+k, ac(name,k))
        if name != "A":
            r.line(name+" KL removed", ac("A","kl")-ac(name,"kl"),ac("A","kl"),f=ratio)
            r.line(name+" errors back", ac(name,"recoveredErr"),ac("A","errors"),f=ratio)
    r.line("C all back",ac("C","recovered"), ac("A","chg"),f=ratio)
    r.line("S vs D removed",ac("D","kl")-ac("S","kl"),ac("A","kl"),f=ratio)
    r.line("S natural vs equal",ac("equalS","kl")-ac("naturalS","kl"),ac("A","kl"),f=ratio)
    for name in ("T","B","L","S"):
        r.line("S-only over natural "+name,ac("natural"+name,"kl")-ac("S","kl"),ac("A","kl"),f=ratio)
    for j,name in enumerate(("R","all")):
        r.line(name+" 4 quadratic bound",d.x["pred_bounds"][:,j])
        r.line(name+" 4 bound energy weighted",d.x["pred_bounds"][:,j]*d.x["pred_energies"][:,0],
               d.x["pred_energies"][:,0],f=ratio)
    e = d.x["pred_energies"]
    r.line("quadratic projection y vs -x", -e[:,2],e[:,0],f=ratio)
    r.line("cosine y vs -x", -e[:,2],e[:,0],e[:,1],f=cosine)
    for a in ("S","D","T","B"):
        ids = d.x[("mask_" if a in ("S","D") else "pred_")+a]
        r.line(a+" natural quadratic projection",np.take_along_axis(d.x["pred_load"],ids,axis=1).sum(1))
    for k in ("ceZ","accZ","accN","fixed","damaged","wrongBoth"):
        r.line("W at zero "+k,d.eff("W",k,0))


def trajectories(d,r):
    print("After release relative to simultaneous baseline. r independent, h half-rate, l matched length.")
    fields = EFFECTS
    print("Arm t", *fields)
    for j,a in enumerate(ARMSET):
        for i,t in enumerate(TIMES):
            if t > LIMITS.get(a,256):
                continue
            if a in ("Z","rZ","hZ"):
                continue
            values(f"{a} {t}", *d.x["score_effects"][:,i,j].mean(0))
    for a in ("W","M","V","F","rW","rM","rV","rF"):
        for t in (4,16,64,256):
            for k in ("chg","alpha","kl","accZ","norm2"):
                r.line(f"{a} {t} {k}",d.eff(a,k,t))
    for t in TIMES[1:]:
        r.line(f"W {t} recovery | stable old", d.eff("W","stableBack",t),d.eff("W","stable",t),f=ratio)
        r.line(f"W {t} recovery | stable old error", d.eff("W","stableWrongBack",t),d.eff("W","stableWrong",t),f=ratio)
        r.line(f"W {t} stable | old error", d.eff("W","stableWrong",t),d.eff("W","initialWrong",t),f=ratio)
        r.line(f"W {t} to old | old error", d.eff("W","toOldWrong",t),d.eff("W","initialWrong",t),f=ratio)
        r.line(f"W {t} signed alignment on y",d.eff("W","dot0",t),d.eff("W","norm2",0),f=ratio)
    for a in ("W","M"):
        for t in (1,4,16,64):
            r.line(f"l{a}−{a} changes {t}",d.eff("l"+a,"chg",t)-d.eff(a,"chg",t))
    print("Factorial interactions", *EXTRA)
    for j,key in enumerate(INTER):
        for i,t in enumerate(TIMES):
            if t:
                values(f"{key} {t}", *d.x["score_inter"][:,i,j].mean(0))
    for k in ("M|W","V|W","MV|W"):
        for t in (4,64,256):
            r.line(f"{k} +{t} changed",d.inter(k,"chg")[:,TIMES.index(t)])
    for a in ACTIONS:
        for t in (4,16,64,256):
            k = list(STOPS).index(t)
            u = lambda key:d.move(a,"independent", key)[:,k]
            r.line(f"cos paired R relative move {a} {t}",u("cosNum"),u("truth2"),u("pred2"),f=cosine)
            r.line(f"R repeat sign raw {a} {t}",u("signRaw"))


def dynamics(d,r):
    l, half, other = d.x["score_L"].transpose(2,0,1)
    h, hh = d.forecast("H"), d.forecast("half")
    methods = {"H":h, "K":d.forecast("K"), "diag":d.forecast("diagonal"), "no":d.forecast("none"),
               "scalar":d.forecast("ray"), "exp":d.forecast("exp"), "repeat":other, "LOO":loo(l),
               "half":hh, "zero":np.zeros_like(l)}
    print("Signed memory L(t) means")
    print("t full half",*methods)
    for i,t in enumerate(STOPS):
        values(str(t),l[:,i].mean(),half[:,i].mean() if t<=64 else np.nan,
               *(x[:,i].mean() if i<x.shape[1] else np.nan for x in methods.values()))
    print("L 1..16 and reversal controls")
    a,b = first(l),first(half)
    for name,v in methods.items():
        r.line(name+" relative MSE",mean_square((l[:,:17]-v[:,:17])[:,1:]),mean_square(l[:,1:17]),f=ratio)
        r.line(name+" exact crossing",a==first(v))
        r.line(name+" within one crossing",abs(a-first(v))<=1)
    for actual,fcst,label in ((a,first(h),"full"),(b,first(hh),"half")):
        print("crossing histogram",label,"bins 1..17 observed, predicted")
        print(*np.bincount(actual,minlength=18)[1:])
        print(*np.bincount(fcst,minlength=18)[1:])
        med = np.median(np.stack([np.delete(actual,j) for j in range(len(actual))]),axis=1)
        r.line(label+" LOO median within one",abs(actual-med)<=1)
        r.line(label+" mean crossing index",actual)
        r.line(label+" observed minus forecast",actual-fcst)
        r.line(label+" within one",abs(actual-fcst)<=1)
        r.line(label+" within one − fixed 3", (abs(actual-fcst)<=1).astype(float)-(abs(actual-3)<=1))
    r.line("half-rate H / native prediction MSE",mean_square(half[:,1:17]-hh[:,1:17]),
           mean_square(half[:,1:17]-h[:,1:17]),f=ratio)
    r.line("observed−predicted delay",b-a-first(hh)+first(h))
    for k in (4,8,16,64,256):
        i = list(STOPS).index(k)
        r.line("L W +"+str(k),l[:,i])
        r.line("L repeat W +"+str(k),other[:,i])
    print("R trajectory: sign on movement from t0, cosine, relative SSE, raw contrast sign and SSE")
    for a in ACTIONS:
        for name in MOTION:
            if a=="V" and name not in ("pop","independent"):
                continue
            for label,idx in (("1..16",slice(1,17)),("64",[list(STOPS).index(64)]),("256",[-1])):
                if name == "pop" and label != "1..16" and a != "W":
                    continue
                get = lambda k:d.move(a,name,k)[:,idx].mean()
                values(f"{a} {name} {label}",get("sign"), cosine(get("cosNum"),get("truth2"),get("pred2")),
                       ratio(get("error2"),get("truth2")),get("signRaw"),ratio(get("rawError2"),get("raw2")))
    print("Blind choice forecasts and conditional reconstructions")
    print("arm method time",*CHOICES,"F1 recall precision recallIfNewWrong")
    for a in ACTIONS:
        for name in PREDICT:
            if a in ("V","F") and name not in ("pop","hold","independent","givenPop","givenHold"):
                continue
            for t in (1,2,4,8,16,32,64,128,256) if a=="W" else (1,4,16):
                row = [d.choice(a,name,k,t).mean() for k in CHOICES]
                c, guess, hits, _, _, wrong, wh = row[:7]
                values(f"{a} {name} {t}",*row,f1(hits,c,guess),ratio(hits,c),ratio(hits,guess),ratio(wh,wrong))
    for name in PREDICT:
        get = lambda key:d.choice("W",name,key,4)
        r.line(name+" W +4 F1",get("both"),get("chg"),get("guess"),f=f1)
        r.line(name+" W +4 recall",get("both"),get("chg"),f=ratio)
        r.line(name+" W +4 precision",get("both"),get("guess"),f=ratio)
        actual = d.eff("W","alpha")[:,TALPHA]
        estimate = d.choice("W",name,"alpha")[:,TALPHA]
        r.line(name+" W relative alpha MSE",mean_square(actual-estimate),mean_square(actual),f=ratio)
    for t in (1,4,8,16,64,256):
        c = d.choice("W","pop","alpha",t)
        actual = d.eff("W","alpha",t)
        r.line(f"W alpha sign match +{t}",.5+.5*np.sign(c*actual))
        r.line(f"W alpha actual−predicted +{t}",actual-c)
        r.line(f"W +{t} F1 population",*(d.choice("W","pop",k,t) for k in ("both","chg","guess")),f=f1)


def exchange(d,r):
    x = d.x
    idx = np.arange(d.n)
    tau, lag = x["vel_tau"],x["vel_lag"]
    print("Velocity transfer times tau 1..12 and lags 1..8")
    print(*np.bincount(tau,minlength=13)[1:])
    print(*np.bincount(lag,minlength=9)[1:])
    print("Scramble energy ratio and initial projected alignment, first step norms P mirror mix matchP, max match error")
    values("controls",*x["vel_fit"].mean(0),*x["vel_norms"].mean(0),x["vel_mismatch"].max())
    r.line("P mirror first effect ratio",x["vel_norms"][:,1],x["vel_norms"][:,0],f=ratio)
    r.line("P scramble first effect ratio",x["vel_norms"][:,2],x["vel_norms"][:,0],f=ratio)
    r.line("P scramble H energy ratio",x["vel_fit"][:,0])
    r.line("m forecast pooled cosine",*(x["vel_moment"][:,i] for i in (2,0,1)),f=cosine)
    print("Velocity L after transfer, predicted W, P, Q, and actual W, P, Q")
    for j in range(9):
        p = x["vel_l"][:,0,j]
        w = x["vel_expected"][:,j]
        values(f"lag {j}",w.mean(),p.mean(),(w-p).mean(),
               *(x["vel_curves"][:,j,NAMES.index(a),0].mean() for a in ("W","P","Q")))
    values("at graft predicted |L(W)|, measured |L(W)|, W change",abs(x["vel_origin"]).mean(),
           abs(x["vel_curves"][:,0,1,0]).mean(),x["vel_curves"][:,0,1,1].mean())
    rows("At tau+k vs Z",{a:np.stack([d.vel(a,k) for k in VCOLS],axis=1) for a in NAMES},VCOLS)
    for a in ("W","P","Q","G","mirror","scramble","matchP","matchQ"):
        for k in ("L","chg","alpha","accZ"):
            r.line(a+" "+k,d.vel(a,k))
    r.line("effect cosine P vs W-Q",*(x["vel_d"][idx,lag,j] for j in (2,0,1)),f=cosine)
    r.line("effect SSE P / W-Q",x["vel_d"][idx,lag,3],x["vel_d"][idx,lag,1],f=ratio)
    r.line("fraction with P negative projection",d.vel("P","L")<0)
    r.line("fraction L(Q) > L(W)",d.vel("Q","L")>d.vel("W","L"))
    actual = d.vel("P","L")
    pred = x["vel_l"][idx,0,lag]
    for j,k in enumerate(("H","K","inertia","scalar")):
        y = x["vel_l"][idx,j,lag]
        r.line("P "+k+" signed error",actual-y)
        r.line("P "+k+" MSE / zero",(actual-y)**2,actual**2,f=ratio)
    fixed = x["vel_fixed"][:,:,1:]
    # Choose the best common predicted timing on all other starts.
    chosen = loo(fixed).reshape(d.n,-1).argmin(1)
    same = fixed.reshape(d.n,-1)[idx,chosen]
    r.line("P H MSE / timing on other starts",(actual-pred)**2,(actual-same)**2,f=ratio)
    r.line("P H MSE / LOO curve",(actual-pred)**2,(actual-loo(actual))**2,f=ratio)
    for name in METHODS:
        args = [d.vc(name,k) for k in PRED_COLS]
        values("pair "+name,*(v.mean() for v in args))
        r.line("Exchange "+name+" F1",args[2],args[0],args[1],f=f1)
        r.line("Exchange "+name+" precision",args[2],args[1],f=ratio)
        r.line("Exchange "+name+" recall",args[2],args[0],f=ratio)


def dose_test(d):
    from dose import DOSE, METRICS
    s = d.x["dose"]
    r = Report(d.n,1854050)
    print("Independent amplitude and denominator challenge")
    print("Time arm",*METRICS)
    for i,t in enumerate(range(17)):
        for j,name in enumerate(DOSE):
            values(f"{t} {name}", *s[:,j,i].mean(0))
    l = s[:,:,1:,0]
    h = d.forecast("H")[:,1:17]
    err = ((l-h[:,None])**2).mean(2)
    r.line("H MSE eighth/native", err[:,1],err[:,0], f=ratio, lt=.65)
    r.line("H MSE fixed/native", err[:,2],err[:,0], f=ratio, lt=.80)
    r.line("pop MSE / H native",mean_square(l[:,0]-l[:,4]),err[:,0],f=ratio,lt=.65)
    r.line("H MSE fixed eighth/native", err[:,3],err[:,0], f=ratio)
    r.line("MSE interaction",err[:,0]+err[:,3]-err[:,1]-err[:,2])
    for j,name in enumerate(DOSE[:4]):
        r.line("H vs zero "+name,err[:,j],mean_square(l[:,j]),f=ratio)
        r.line("H within one "+name,abs(first(s[:,j,:,0])-first(d.forecast("H")))<=1)
    r.line("population within one",abs(first(s[:,0,:,0])-first(s[:,4,:,0]))<=1)
    r.summary()


def individual(d):
    print("Per-start summaries. Full arrays in evidence.npz")
    print("seed W alpha0 change0 Mchg4 Vchg4 Wchg4 Wkl64 Wkl256 Hcross actual halfCross halfActual alpha4f alpha4 pair4F1 tau lag L_P_hat L_P")
    pred = first(d.forecast("H"))
    obs = first(d.x["score_L"][:,:,0])
    hp = first(d.forecast("half"))
    hb = first(d.x["score_L"][:,:,1])
    for i,seed in enumerate(d.x["seed"]):
        fc = lambda name:d.choice("W","pop",name,4)[i]
        lag = d.x["vel_lag"][i]
        values(str(seed),d.eff("W","alpha",0)[i],d.eff("W","chg",0)[i],
               *(d.eff(a,"chg",4)[i] for a in ("M","V","W")),d.eff("W","kl",64)[i],
               d.eff("W","kl",256)[i],pred[i],obs[i],hp[i],hb[i],fc("alpha"),fc("actualAlpha"),
               f1(fc("both"),fc("chg"),fc("guess")),d.x["vel_tau"][i],lag,
               d.x["vel_l"][i,0,lag],d.vel("P","L")[i])



def echo_test(d):
    from echo import DELAYS, NAMES, KEYS
    r = Report(d.n,1856050)
    s = d.x["echo_result"]
    print("Delayed graft t, +4 on stock trajectory", *KEYS)
    for i,t in enumerate(DELAYS):
        for j,name in enumerate(("M","V")):
            for k,arm in enumerate(NAMES):
                values(f"{t} {name} {arm}",*s[:,i,j,k].mean(0))
    c = s[:,:,:,:,0]
    r.line("M/V changes at zero",c[:,0,0,1],c[:,0,1,1], f=ratio,gt=3.)
    r.line("V echo at 256",c[:,-1,1,1],gt=.00010)
    r.line("M echo at 256",c[:,-1,0,1],lt=.00005)
    r.line("V echo 256 / 0",c[:,-1,1,1],c[:,0,1,1],f=ratio,gt=.20)
    r.line("M 64 ongoing−inherited",c[:,-2,0,0]-c[:,-2,0,1],gt=.001)
    r.summary()
    for i,t in enumerate(DELAYS):
        for j,b in enumerate(("M","V")):
            raw = d.x["echo_decomposition"][:,i,j]
            r.line(f"age {t} {b} moment² / initial",raw[:,1],raw[:,0],f=ratio)
            r.line(f"age {t} {b} inherited² / initial",raw[:,2],raw[:,0],f=ratio)
            r.line(f"age {t} {b} cos actual inherited",raw[:,3],raw[:,1],raw[:,2],f=cosine)
            for k in (1,3,4):
                g = lambda key:s[:,i,j,k,KEYS.index(key)]
                label = f"age {t} {b} {NAMES[k]}"
                r.line(label+" changed",g("change"))
                r.line(label+" recall of ongoing",g("same"),g("true"),f=ratio)
                r.line(label+" precision",g("same"),g("change"),f=ratio)
                r.line(label+" cosine displacement",g("dot"),g("weight2"),g("ongoing2"),f=cosine)


def matched_outputs(d):
    from match import ROWS, COLS
    m = d.x["match"].mean(1)
    r = Report(d.n,1857050)
    print("Scalar logit response calibrated on the other panel")
    print(*COLS)
    for j,name in enumerate(ROWS):
        q = lambda field:m[:,j,COLS.index(field)]
        values(name,*m[:,j].mean(0))
        r.line(name+" held dose / C",q("actual"),q("target"),f=ratio)
        r.line(name+" exact restoration",q("recover"),q("eligible"),f=ratio)
        r.line(name+" restoration of errors",q("backWrong"),q("errors"),f=ratio)
        r.line(name+" accuracy vs stock",q("accZ"))
        r.line(name+" held scale",q("scale"))
    print("max scale",d.x["match"][:,:,:,0].max())


def repeatability(d,r):
    from reliability import ARMS, KEYS
    x = d.x["cross"]
    print("Independent suffix cross products",*KEYS)
    for i,t in enumerate(TIMES):
        for j,a in enumerate(ARMS):
            values(f"{a} {t}",*x[:,i,j].mean(0))
    for a in ARMS:
        for t in (4,16,64,128,256):
            v = x[:,TIMES.index(t),ARMS.index(a)]
            for k,q,label in ((0,1,"weight"),(2,3,"output"),(5,4,"changed twice"),(7,4,"same pair")):
                r.line(f"{a} +{t} repeat {label}",v[:,k],v[:,q],f=ratio)


def persistence(d,r):
    # A crossing may be transient. Use every later measured time for the sustained criterion.
    print("Coarse decay, standardized to initial W KL, all later sampled times through +256")
    for a in ("W","F","rW"):
        kl = d.eff(a,"kl")
        for threshold in (.5,.1,.05):
            remains = np.maximum.accumulate(kl[:,::-1],axis=1)[:,::-1] < kl[:, :1]*threshold
            first_idx = np.argmax(np.column_stack((remains,np.ones(d.n,dtype=bool))),axis=1)
            print(a,threshold,"counts by",*TIMES,"or later",*np.bincount(first_idx,minlength=len(TIMES)+1))
            for t in (16,64,256):
                r.line(f"{a} sustained KL<{threshold} by {t}",remains[:,TIMES.index(t)])
    for a in ("W","M","V","F"):
        for t in (4,16,64,256):
            r.line(f"{a} +{t} exact wrong among changes", d.eff(a,"wrongBoth",t),
                   d.eff(a,"chg",t),f=ratio)
            r.line(f"{a} +{t} KL / initial W",d.eff(a,"kl",t), d.eff("W","kl",0), f=ratio)
    for t in (4,16,64,256):
        for a in ("M","V"):
            r.line(f"{a} +{t} change vs repeat",d.eff(a,"chg",t)-d.eff("r"+a,"chg",t))
        r.line(f"V minus M +{t} change", d.eff("V","chg",t)-d.eff("M","chg",t))
        r.line(f"F minus W +{t} change", d.eff("F","chg",t)-d.eff("W","chg",t))

def report(raw):
    d = Data(raw)
    print("Dataset fingerprint",digest(raw))
    for k in sorted(raw):
        if k.startswith("sha_"):
            print(k,sha(raw[k]))
    r = primary(d)
    v = extra_tests(d)
    describe(d)
    acute_details(d,r)
    trajectories(d,r)
    dynamics(d,r)
    exchange(d,v)
    dose_test(d)
    echo_test(d)
    matched_outputs(d)
    repeatability(d,r)
    persistence(d,r)
    individual(d)


if __name__ == "__main__":
    report(load())
