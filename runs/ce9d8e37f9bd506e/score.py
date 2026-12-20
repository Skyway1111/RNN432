"""Score whole paired layouts. No resampling across the five fixed models."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FINAL = 2**30
MIX = np.array([1/6, 5/6])
SEED = 5489000


def load(age, small=False):
    with np.load(HERE/(("small" if small else "large")+str(age)+".npz")) as z:
        x = z["values"]
        d = {key: x[..., i] for i, key in enumerate(z["keys"])}
        d["edges"] = z["edges"]
        return d


def grouped(d, key):
    v = d[key]
    if v.shape[2] == 1:
        return v
    return v.reshape(len(v), 5, 2, 4).sum(3)


def total(d, key):
    g = grouped(d, key)
    return g[..., 0] if g.shape[-1] == 1 else g@(MIX if key == "G" else MIX**2)


def fields(a, b):
    x = []
    for d in (a, b):
        x.extend([total(d, "G"), total(d, "V")])
    x.extend([total(b, name) for name in ("I", "oracle", "short", "flatI")])
    x.extend([b[key][:, :, 4:7].sum(2) for key in ("Rhinge", "Rchord")])
    for side in range(2):
        g = grouped(b, "G")[:, :, side]
        g = g-g.mean(0)
        x.extend([g, g*g])
        x.extend(grouped(b, key)[:, :, side] for key in ("V", "Pwork", "Gwork"))
    return np.stack(x, 1)


def metrics(mu, count):
    start, v0, final, v1, i, oracle, short, flat, hinge, chord, *work = np.moveaxis(mu, -2, 0)

    def sum5(a):
        return a.sum(-1)

    t0 = sum5(start*(1-start))
    t1 = sum5(final*(1-final))
    scores = [sum5(v1)/sum5(i), sum5(oracle)/sum5(i), sum5(short)/sum5(i),
              sum5(v1)/sum5(flat), (sum5(v1)/t1)/(sum5(v0)/t0), sum5(hinge)/sum5(chord)]
    for j in (0, 5):
        x, xx, v, pc, gc = work[j:j+5]
        var = (xx-x**2)*count/(count-1)
        scores.append(sum5(pc*(var+v))/sum5(gc*var))
    return np.stack(scores, -1)


def bounds(x, fn, seed=SEED):
    n = len(x)
    center = fn(x.mean(0))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(20):
        weights = rng.multinomial(n, np.full(n, 1/n), size=500)/n
        m = (weights@x.reshape(n, -1)).reshape(500, *x.shape[1:])
        draws.append(fn(m))
    draws = np.concatenate(draws)
    sd = draws.std(0, ddof=1)
    z = np.quantile(np.max(abs((draws-center)/sd), axis=-1), .95)
    return np.stack((center, center-z*sd, center+z*sd), -1), z


def registered():
    start, final = load(0), load(FINAL)
    data = fields(start, final)
    bands, z = bounds(data, lambda m: metrics(m, len(data)))
    print("Registered P1-P4, 512 paired layouts, 10k bootstrap, joint 95%, critical", round(z, 5))
    labels = ("V/I", "Vmin/I", "short/I", "V/flatI", "(V/T) growth", "Rhinge/Rchord 7-9",
              "cost ratio early", "cost ratio late")
    for label, (m, lo, hi), cutoff, sign in zip(labels, bands, (.65, .55, .10, .90, 1.5, .85, 1., 1.), ">><<><<>"):
        passed = lo > cutoff if sign == ">" else hi < cutoff
        print(f"{label:20} {m:.7f} [{lo:.7f},{hi:.7f}] {sign}{cutoff} {'PASS' if passed else 'MISSED'}")
    print("individual starts in that order of contrasts")
    for s in range(5):
        print("s"+str(s), metrics(data.mean(0)[:, s:s+1], len(data)).round(6))
    print("terminal branch per model, row count, Gwork, Pwork, variance G, mean V, jitter/G, PC/GC, A")
    for side in range(2):
        n, gc, pc, v = (grouped(final, key)[:, :, side].mean(0) for key in ("rows", "Gwork", "Pwork", "V"))
        variance = grouped(final, "G")[:, :, side].var(0, ddof=1)
        print(("early", "late")[side])
        for i in range(5):
            print(i, int(n[i]), round(gc[i]), round(pc[i]), "%.6g %.6g %.4f %.4f %.4f" %
                  (variance[i], v[i], v[i]/variance[i], pc[i]/gc[i], pc[i]*(1+v[i]/variance[i])/gc[i]))
        print("pooled counterfactual A: no jitter, nested, edge, pooled, iid bend, flat edge, iid flat, unaligned")
        k = [np.zeros(5)]+[grouped(final, name)[:, :, side].mean(0)
                            for name in ("oracle", "V", "pool", "I", "flatV", "flatI", "unaligned")]
        print(np.round([np.sum(pc*(variance+a))/np.sum(gc*variance) for a in k], 6))
    return start, final


def describe(d):
    per = {name: total(d, name).mean() for name in d if name != "edges"}
    t = total(d, "G").mean(0)
    n = d["rows"][0, 0].sum()
    print("G by model", t.round(6), "T", np.mean(t*(1-t)))
    print("branch-weighted whole grid per estimate    absolute      N x value       / I")
    for name in ("I", "V", "occupancy", "cauchy", "oracle", "loss", "pool", "short", "smallmid", "mid", "wide",
                 "q0", "q1", "q2", "single", "edge", "flatI", "flatV", "unaligned", "I3", "I8", "I16",
                 "Rleaders", "Rchord", "Rhinge", "Rzero", "Ileaders", "Ichord", "Ihinge", "Izero"):
        print(f"{name:38} {per[name]:.8g} {per[name]*n:.8g} {per[name]/per['I']:.6f}")
    print("arrival k, rows, active-row and cell fractions, G/P work per row (setup pro rata), mean I,row x1e3,",
          "V/I, oracle/I, short/I, single/I, Rleaders/I, Rchord/I, Rhinge/I, Rzero/I")
    for j in range(d["G"].shape[-1]):
        a = {key: v[:, :, j].mean() for key, v in d.items() if key != "edges"}
        n = a["rows"]
        print(j+3, int(n), *(f"{x:.5f}" for x in [a["changed"]/n, a["switches"]/a["cells"]]),
              round(a["Gwork"]/n), round(a["Pwork"]/n),
              round(a["I"]*d["rows"][0, 0, 4*(j//4):4*(j//4+1)].sum()**2/n*1e3, 5),
              *(f"{a[key]/a['I']:.5f}" for key in
                ("V", "oracle", "short", "single", "Rleaders", "Rchord", "Rhinge", "Rzero")))
    print("group (4*band+2*left+right), mean count, switch fraction, share I, V/I, oracle/I, occupancy floor/I, Cauchy floor/I")
    for b, group in enumerate(d["edges"].mean(0)):
        print("branch", b)
        for label, values in zip((0, 1, 4, 5, 6, 7, 8, 10), group):
            count, changing, ii, *rest = values
            if count and ii:
                print(label, round(count, 2), *(f"{x:.5f}" for x in
                       [changing/count, ii/group[:, 2].sum(), *(r/ii for r in rest)]))


def ages():
    for small, times in ((False, [0, *(2**t for t in range(20, 31))]), (True, [0, 2**24, 2**26, FINAL])):
        print("small" if small else "large", "age in sequences, panels, acc, N*I, N*V, N*V/T, V/I, min/I, short/I,",
              "Rchord/I, Rhinge/I, Rleaders/I, Rzero/I")
        for age in times:
            d = load(age, small)
            mu = total(d, "G").mean(0)
            t = np.mean(mu*(1-mu))
            n = d["rows"][0, 0].sum()
            i = total(d, "I").mean()
            v = total(d, "V").mean()
            print(age, len(d["G"]), *(f"{x:.6f}" for x in (mu.mean(), n*i, n*v, n*v/t)),
                  *(f"{total(d, name).mean()/i:.5f}" for name in
                    ("V", "oracle", "short", "Rchord", "Rhinge", "Rleaders", "Rzero")))


def replay():
    small = load(FINAL, True)
    x = np.column_stack([total(small, key).mean(1) for key in ("V", "I")])
    bands, z = bounds(x, lambda a: a[..., :1]/a[..., 1:], SEED+1)
    print("P5 M4,3 V/I > .60, 256 layouts, bootstrap 95%", bands.round(6))
    for family in ("large", "small"):
        f = np.load(HERE/("forecast-"+family+".npy"))
        obs = np.load(HERE/("realized-"+family+".npy"))
        delta = obs-f[..., 0, None]
        risk = np.mean(delta**2, -1)
        pred = f[..., 1]
        print("direct", family, "dimensions", obs.shape, "bias", np.mean(delta))
        print("per layout schedule, empirical/predicted; empirical/independent")
        for j in range(f.shape[1]):
            print(j, risk[:, j].sum()/pred[:, j].sum(), risk[:, j].sum()/f[:, j, :, 2].sum())
        x = np.stack([risk, pred], -1).sum(-2)
        if family == "large":
            x = x.reshape(len(x), 2, 2, 2).sum(1)
        bands, z = bounds(x, lambda a: a[..., 0]/a[..., 1], SEED+2)
        print("pooled by branch, 95% simultaneous whole-layout bootstrap", bands.round(6))
        print("empirical/predicted by schedule and model", (risk.sum(0)/pred.sum(0)).round(6))
        # Extra checks on conditional calibration. Train baselines on exact first-half forecasts.
        split = len(obs)//2
        independent = f[..., 2]
        prior = pred[:split].mean(0)
        scale = (pred[:split]*independent[:split]).sum(0)/(independent[:split]**2).sum(0)
        actual = risk[split:]
        reference = (pred[split:]-actual)**2
        controls = (independent[split:], prior, independent[split:]*scale)
        excess = np.stack([(((a-actual)**2-reference)/prior**2).mean((1, 2)) for a in controls], -1)
        ci, _ = bounds(excess, lambda y: y, SEED+19)
        print("exploratory normalized squared loss vs predicted V on second half of layouts")
        print("independent, fixed per model+schedule, rescaled independent, simultaneous 95%", ci.round(7))


def report():
    a, b = registered()
    for age, d in ((0, a), (FINAL, b)):
        print("M16,10 age", age)
        describe(d)
    ages()
    print("M4,3 final")
    describe(load(FINAL, True))
    replay()


if __name__ == "__main__":
    report()
