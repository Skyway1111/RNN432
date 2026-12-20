"""Score only saved forecasts and independent layout draws."""
import sys
import numpy as np

from design import CAPS, HERE, N, POWERS, R, TEST, TMP, h, schedule_control
from moments import stack


def load(path):
    with np.load(path) as z:
        return dict(z)


def intervals(terms, seed=5528000):
    """Live learner clusters include the full independent calibration and layout record."""
    num, den = np.array(list(terms.values())).transpose(1, 2, 0)
    n = len(den)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=10000)
    mean = num.mean(0)/den.mean(0)
    draws = (weights @ num)/(weights @ den)
    sd = draws.std(0, ddof=1)
    z = np.quantile(np.max(np.abs((draws-mean)/sd), axis=1), .95)
    return z, np.stack((mean, mean-z*sd, mean+z*sd), axis=-1)


def show(terms, seed=5528000):
    z, bound = intervals(terms, seed)
    print("10000 learner resamples root", seed, "joint 95% critical", round(z, 5))
    for key, row in zip(terms, bound):
        print(f"{key:38}", *[f"{v:.6f}" for v in row])


def stopped_mse(full, stopped):
    """Remove the sampling variance of paired bias estimates."""
    shift = stopped-full
    return (stopped.var(-1, ddof=1) + shift.mean(-1)**2
            - shift.var(-1, ddof=1)/shift.shape[-1])


def risk(trial):
    return {k: x[..., 0].var(axis=1, ddof=1) for k, x in trial.items()}


def projections(data, m=8, p=h.POWER):
    prefix = f"proj-{m}-{p}-"
    return {key[len(prefix):]: val for key, val in data.items() if key.startswith(prefix)}


def retention(data, p=h.POWER):
    prefix = f"fit-{p}-"
    return {key[len(prefix):]: val for key, val in data.items() if key.startswith(prefix)}


def tests(data, trial):
    v = risk(trial)
    names = ("m1-nested", "m8-nested", *(f"b{b}-0" for b in CAPS))
    print("\nP1 observed / frozen complete-grid variance, point tolerance .90..1.10")
    show({name: (v[name], data[name]) for name in names}, 5528001)
    print("individual ratios, same four columns")
    for i, row in zip(TEST, np.stack([v[k]/data[k] for k in names], 1)):
        print(i, *row.round(5))
    print("\nP2 through P4 pooled terms, one family, strict cutoffs")
    r = projections(data)
    g = r["coarse"] + r["shared"]
    e = g.sum(1)
    fit = retention(data)
    show({
        "P2 nested / role iid <.94": (v["m8-nested"], v["m8-iid"]),
        "P2 role iid / random roles <.96": (v["m8-iid"], v["m8-random"]),
        "P2 tilt / flat role iid <1": (v["m8-iid"], v["m8-flat-iid"]),
        "P2 tilt / flat nested <1": (v["m8-nested"], v["m8-flat"]),
        "P3 upper / M >.65": (g[:, :3].sum(1), e),
        "P3 gap / M >.35": (g[:, 1], e),
        "P3 lower order / M <.15": (g[:, 9], e),
        "P4 own / M >.50": (fit["own"], e),
        "P4 (own-template) / M >.10": (fit["own"]-fit["template"], e),
        "P4 (own-band) / M >.10": (fit["own"]-fit["band"], e),
    })


def describe(data):
    for p in POWERS:
        print("\npower", p)
        for m in (1, 8):
            r = projections(data, m, p)
            print("m", m, "decomposition scaled by 1000*R*m. V,between,within all orders,",
                  "within beyond first,across first,across abs bound")
            print(*(round(x.mean()*1e3, 6) for x in (
                r["v"], r["between"], r["inner"], r["inner"]+r["coarse"].sum(1),
                -r["pair"].sum(1), r["remainder"])))
            print("axes fourth, gap, split, six lower order stats, permutation")
            for col in ("coarse", "shared", "pair", "common"):
                print(f"{col:8}", *(r[col].mean(0)*1000).round(6))
        e = (r["coarse"] + r["shared"]).sum(1)
        fit = retention(data, p)
        print("retained fraction of M at m8")
        for mode, x in fit.items():
            print(f"{mode:14}", f"{x.sum()/e.sum():.6f}", "range", *(np.array([min(x/e), max(x/e)]).round(5)))
        print("learner, p(error), M/V, gap/M, own, other W, band, shared, sham")
        for i, row in zip(TEST, np.stack([data["role-"+str(p)][:, 0].mean(1), e/r["v"],
                                          (r["coarse"][:, 1]+r["shared"][:, 1])/e,
                                          *(fit[key]/e for key in ("own", "template", "band", "exchange", "sham"))], 1)):
            print(i, *row.round(5))
    print("\nPooled tilt differences (tilt minus flat), scaled by 1000*R*m")
    for m in (1, 8):
        def split(p):
            r = projections(data, m, p)
            return 1000*np.array([r['v'], -r['coarse'].sum(1), r["inner"]+r["coarse"].sum(1),
                                  -r["pair"].sum(1)]).mean(1)
        delta = split(h.POWER)-split(1.)
        print("m", m, "iid, -coarse, remainder, -across, total", *delta.round(6), round(delta.sum(), 6))
    print("Per learner tilt/flat forecasts, iid and nested")
    print(np.c_[TEST, data['m8-iid']/data['m8-flat-iid'], data['m8-nested']/data['m8-flat']].round(5))


def strict(trial, data):
    print("\nStrict caps. Full Var, stopped Var, bias, stopped MSE via paired E(stop-full)^2",
          "unbiased with variance subtraction. Error units. 2880 dense iid equivalent.")
    p = data['mean']
    ref = p*(1-p) + projections(data)["v"]/(2*R*N)
    comparisons = {}
    for cap in CAPS:
        for j, schedule in enumerate((h.schedule(cap, h.GC), schedule_control(cap))):
            name = f"b{cap}-{j}"
            print(name, "repeats", *schedule, "planned rows", schedule @ h.MULT)
            print("predicted variance, abs bound, role iid, within, across x1e6",
                  *(data[f"budget-{cap}-{j}"].mean(0)*1e6).round(5))
            full, stopped, paid, done, price, mass = trial[name].transpose(2, 0, 1)
            df = stopped-full
            v = stopped.var(1, ddof=1)
            mse = stopped_mse(full, stopped)
            comp = ref/(cap//2880)
            print("observed x1e6", *(round(1e6*x, 5) for x in
                  (full.var(1, ddof=1).mean(), v.mean(), df.mean(), mse.mean())),
                  "MSE/iid", round(mse.sum()/comp.sum(), 5),
                  "mean paid %", round(100*paid.mean()/cap, 3),
                  "stopped fraction", round((done<1).mean(), 5),
                  "completion", round(done.mean(), 5),
                  "mean full cost", round(price.mean(), 2))
            print("learner, full variance x1e6, MSE x1e6, stop fraction, mass done, bias x1e3")
            for i, row in zip(TEST, np.stack([full.var(1, ddof=1)*1e6, mse*1e6,
                                              (done<1).mean(1), mass.mean(1), df.mean(1)*1e3], 1)):
                print(i, *row.round(5))
            if j == 0:
                baseline = mse
            else:
                comparisons[f"{cap}: variable / uniform stopped"] = (baseline, mse)
    show(comparisons, 5528002)


def score(data, trial):
    tests(data, trial)
    print("\nPredicted, observed complete variance x1e6, observed/predicted,",
          "mean full active price, mean error minus calibration x1e3.")
    v = risk(trial)
    for key, x in trial.items():
        full_cost = x[..., 1] if key.startswith("m") else x[..., 4]
        print(f"{key:15}", *(round(t, 6) for t in
              (data[key].mean()*1e6, v[key].mean()*1e6, v[key].sum()/data[key].sum(),
               full_cost.mean(), (x[..., 0].mean()-data["mean"].mean())*1e3)))
    contrasts = {f'm8 nested / {k}': (v["m8-nested"], v[f"m8-{k}"])
                 for k in ('coarse', 'global', 'gap')}
    contrasts['m1 nested / iid'] = v['m1-nested'], v['m1-iid']
    print("Secondary controls")
    show(contrasts, 5528003)
    describe(data)
    strict(trial, data)


if __name__ == '__main__':
    if "pack" in sys.argv:
        np.savez_compressed(TMP/"trial.npz", **stack([load(TMP/f"trial-{i}.npz") for i in TEST]))
    if "forecast" in sys.argv:
        describe(load(HERE/"forecast.npz"))
    else:
        score(load(HERE/"forecast.npz"), load((TMP if "pack" in sys.argv else HERE)/"trial.npz"))
