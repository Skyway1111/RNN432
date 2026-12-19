"""Registered tests and descriptive decompositions from the saved evidence."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from experiment import ARMS, PAIR
from forecast import VARIANTS
from recount import select


@lru_cache(maxsize=2)
def resamples(n):
    rng = np.random.default_rng(902400)
    out = np.empty((10000, n))
    offset = n*np.arange(100)[:, None]
    for i in range(0, len(out), 100):
        ix = rng.integers(n, size=(100, n))+offset
        out[i:i+100] = np.bincount(ix.ravel(), minlength=n*100).reshape(100, n)
    return out


def summarize(rows):
    """Each column is a paired contrast over independent starts."""
    if not rows:
        return
    data = np.column_stack(list(rows.values())).astype(float)
    if not len(data):
        print("Empty subgroup", *rows)
        return
    assert np.isfinite(data).all()
    boot = resamples(len(data))@data/len(data)
    for name, value, (lo, hi) in zip(rows, data.mean(0), np.quantile(boot, [.025, .975], axis=0).T):
        print(f"{name:46} {value: .6f} [{lo: .6f}, {hi: .6f}] n={len(data)}")


def contrast(name, y, group):
    if not group.any() or group.all():
        print(name, "inconclusive, empty subgroup")
        return
    w = resamples(len(group))
    n, m = w@group, w@(~group)
    ok = (n > 0) & (m > 0)
    draws = (w@(y*group))[ok]/n[ok]-(w@(y*~group))[ok]/m[ok]
    lo, hi = np.quantile(draws, [.025, .975])
    print(f"{name:46} {y[group].mean()-y[~group].mean(): .6f} [{lo: .6f}, {hi: .6f}]"
          f" n={group.sum()},{(~group).sum()} valid={ok.sum()}")


def avg(x):
    return np.mean(x, axis=1)


def opposite(x):
    return x[:, 0]*x[:, 1] < 0


def marks(x):
    if not len(x):
        return "empty"
    return " ".join(f"{v:.6g}" for v in np.quantile(x, [0, .1, .5, .9, 1]))


def describe(z):
    log, meta, cut, c = [z[k] for k in ("log", "meta", "state", "constants")]
    seed, t, j, p, _ = meta.T
    rows = np.arange(len(seed))
    a = p*cut[rows, 0, j]
    b, d, e, u, v, w, intercept, root, g1 = c.T
    print("Screen independent initializations", len(log), "range", *log[[0, -1], 0])
    print("Eligibility flags bit 1 yes, 2 both, 4 other side, 8 all tied. Counts", np.bincount(log[:, 4]))
    total = (log[:, 1] != 0).mean()
    half = 1.96*np.sqrt(total*(1-total)/len(log))
    print(f"eligible {len(meta)}/{len(log)} fraction {total:.6f} (Wald [{total-half:.6f},{total+half:.6f}])")
    print("p positive, j=0, D>0, E<0, u<0, opposite d, initial common closure",
          sum(p > 0), sum(j == 0), sum(d > 0), sum(e < 0), sum(u < 0), sum(d*e < 0),
          ((cut[:, 0, 2:6].reshape(-1, 2, 2)@abs(cut[:, 0, :2, None])) <= 0).all((1, 2)).sum())
    print("Min p10 p50 p90 max")
    for name, x in {"step": t, "A": a, "B": b, "A/B": a/b, "r0": cut[rows, 0, 2+3*j],
                    "D": d, "E": e, "EB": e*b, "v": v, "u": u, "nonnegative G root": root[root >= 0],
                    "G(1)": g1, "|v shift for root 1| u<0": abs(z["vshift"][u < 0, 1])}.items():
        print(name, marks(x))
    print("No nonnegative G root, in [.75,1.25], in [.25,1.75], G(1) positive",
          sum(root < 0), sum(abs(root-1) <= .25), sum(abs(root-1) <= .75), sum(g1 > 0))


def immediate(z):
    print("\nH1. Reflected A at the cut, before training. Q=quadrant, G=whole CE.")
    q, full, weak, qobs, truth = np.moveaxis(z["probe"], 2, 0)
    bq, bg = np.moveaxis(z["batch_probe"], 2, 0)
    d = z["constants"][:, 1]
    signs = np.sign(d)
    qhit = q*truth > 0
    hit = full*truth > 0
    print("Count Q signs both right, whole flips, G hits, Q-only hits, weak hits, elements",
          (q*qobs > 0).all(1).sum(), opposite(truth).sum(), hit.sum(), qhit.sum(), (weak*truth > 0).sum(), hit.size)
    summarize({
        "H1 Q both correct >.95": (q*qobs > 0).all(1),
        "H1 whole reverses <.85": opposite(truth),
        "H1 G minus Q whole sign >.08": avg(hit)-avg(qhit),
        "H1 sgn(D) x true G_L-G_H >0": signs*(truth[:, 0]-truth[:, 1]),
        "G sign per arm": avg(hit),
        "Q whole sign per arm": avg(qhit),
        "weak whole sign per arm": avg(weak*truth > 0),
        "G both correctly signed": hit.all(1),
        "G MAE": avg(abs(full-truth)),
        "weak MAE": avg(abs(weak-truth)),
        "Q MAE for Q": avg(abs(q-qobs)),
        "Q MAE for whole": avg(abs(q-truth)),
        "G error predicting whole L-H difference": abs(np.diff(full-truth)[:, 0]),
        "weak error predicting whole L-H": abs(np.diff(weak-truth)[:, 0]),
        "Q signs per arm on next batch Q": avg(q*bq > 0),
        "G signs per arm on next batch whole": avg(full*bg > 0),
        "Q signs per arm on next batch whole": avg(q*bg > 0),
        "Q flips next batch": opposite(bq),
        "whole flips next batch": opposite(bg),
        "whole/L-H predicted sign monotonic": (truth[:, 0]-truth[:, 1])*signs > 0,
    })
    gap = lambda x: (x[:, 0]-x[:, 1])/d
    print("Normalized gradient jump (L-H)/D min p10 p50 p90 max")
    for key, g in [("full", full), ("weak", weak), ("Q", q), ("observed", truth)]:
        print(key, marks(gap(g)))
    print("Matched v edits, r=1 fixed. G=limit with center u,Rkk and v±.75")
    pred, quad, true = np.moveaxis(z["vprobe"], 2, 0)
    subset = z["constants"][:, 3] < 0
    print("v on full pair counts: opposite full signs, G hits, all entries", opposite(true).sum(),
          (pred*true > 0).sum(), true.size)
    summarize({"v opposite whole signs": opposite(true), "v G signed per arm": avg(pred*true > 0),
               "v G MAE": avg(abs(pred-true)), "v Q mean magnitude": avg(abs(quad)),
               "v changes minus L-H changes": opposite(true).astype(float)-opposite(truth)})
    summarize({"u<0 v opposite signs": opposite(true)[subset],
               "u<0 center shift for root 1 <=.75": (abs(z["vshift"][subset, 1]) <= .75),
               "u<0 G sign agreement": avg(pred[subset]*true[subset] > 0)})


def actual(z):
    print("\nObserved training including missed crossings. X uses p*a_j, negative is across.")
    _, t, j, p, _ = z["meta"].T
    rows = np.arange(len(t))
    cut = z["state"]
    s = np.sign(z["constants"][:, 1])
    raw = z["pre"][rows, :, j]*p[:, None]
    x = z["early"][rows, :, :, j]*p[:, None, None]
    xf = z["final"][rows, :, j]*p[:, None]
    gq, g = np.moveaxis(z["grad1"], 2, 0)
    after = z["after"][:, PAIR]
    m1 = .9*p[:, None]*cut[rows, 1, j, None]+.1*raw[:, PAIR]
    v1 = .999*cut[rows, 2, j, None]+.001*raw[:, PAIR]**2
    a1 = x[:, 0, PAIR]
    q, full = z["probe"][:, :, 0], z["probe"][:, :, 1]

    def down(candidate):
        bias = (t+2)[:, None]
        m = (.9*m1+.1*candidate)/(1-.9**bias)
        v = (.999*v1+.001*candidate*candidate)/(1-.999**bias)
        return m/(np.sqrt(v)+1.e-8)+.001*a1 > 0

    target = down(after)
    forecast = z["guess"][rows, :, :, j]*p[:, None, None]
    before = raw[:, PAIR]
    changed = (abs(before[:, 0]-before[:, 1]) > 1e-12)
    print("first-batch pre L,H sign reversal, >1e-12 different", opposite(before).sum(), changed.sum(),
          "both across after 1", (a1 < 0).all(1).sum(), "neither", (a1 >= 0).all(1).sum())
    summarize({
        "pre mean |L-H|": abs(before[:, 0]-before[:, 1]),
        "pre mean |Vminus-Vplus|": abs(raw[:, 10]-raw[:, 11]),
        "pre different L,H": changed,
        "pre different V": abs(raw[:, 10]-raw[:, 11]) > 1e-12,
        "pre L,H gradient reversals": opposite(before),
        "pre V gradient reversals": opposite(raw[:, 10:12]),
        "post1 actual Q reversals population": opposite(gq),
        "post1 whole reversals population": opposite(g),
        "post1 whole reversals actual batch": opposite(after),
        "second Adam opposite movement": target[:, 0] != target[:, 1],
        "Adam override of batch gradient": avg(target != (after > 0)),
        "G predicts next batch sign": avg(full*after > 0),
        "Q predicts next batch sign": avg(q*after > 0),
        "G predicts second Adam direction": avg((full > 0) == target),
        "G+memory predicts second Adam direction": avg(down(full) == target),
        "Q+memory predicts second Adam direction": avg(down(q) == target),
        "m predicts second Adam direction": avg((m1 > 0) == target),
    })
    both = (a1 < 0).all(1)
    print("Post hoc subset both across at +1")
    summarize({"post1 Q correct for Q": avg(q[both]*gq[both] > 0),
               "post1 G correct for whole": avg(full[both]*g[both] > 0),
               "post1 Q correct for whole": avg(q[both]*g[both] > 0),
               "post1 whole opposite": opposite(g[both]),
               "post1 Adam opposite movement": (target[:, 0] != target[:, 1])[both]})
    for k, name in enumerate(["1", "16", "256", "warm"]):
        a = xf if k == 3 else x[:, k]
        diff = s*(a[:, 3]-a[:, 0])
        summarize({"sgn(D) X_H-X_L at +"+name+(" >0 H2" if k == 2 else ""): diff,
                   "L across at "+name: a[:, 0] < 0,
                   "H across at "+name: a[:, 3] < 0,
                   "L,H opposite input signs at "+name: opposite(a[:, PAIR]),
                   "radial 8 signs at "+name: avg(forecast[:, k, :8]*a[:, :8] > 0)})
    print("Transitions by arm. Any exit, any return, >2 transitions, total, last change after +1536, after +4096")
    for name, ev in zip(ARMS, z["events"].transpose(1, 0, 2)):
        first, back, last, count = ev.T
        print(name, (first > 0).sum(), (back > 0).sum(), (count > 2).sum(), count.sum(),
              (last > 1536).sum(), (last > 4096).sum())


def directed(target, comparator):
    return (target == comparator).all(1)


def outcomes(z):
    y, tie, acc = np.moveaxis(z["sectors"], 2, 0)
    p = z["meta"][:, 3]
    d = z["constants"][:, 1]
    main = y[:, PAIR]
    diff = main[:, 0] != main[:, 1]
    print("\nH2. Warmup at 16384, all starts, no actual crossing required")
    print("arm  only0 both only1 all-tie mean_tie mean_acc bilateral(tie>.01 or acc<.99) changed vs natural")
    for i, name in enumerate(ARMS):
        s = y[:, i]
        print(f"{name:5}", *(sum(s == k) for k in (1, 0, -1, 2)), f"{tie[:, i].mean():.7f} {acc[:, i].mean():.7f}",
              sum((s == 0) & ((tie[:, i] > .01) | (acc[:, i] < .99))), (s != y[:, 9]).sum())
    edge = y[:, 1:8] != y[:, :7]
    print("adjacent changes .25 through 3.75", edge.sum(0))
    print("number of changes histogram", np.bincount(edge.sum(1), minlength=8))
    print("ordered L,H table rows L columns H. Order +1 0 -1 2")
    for a in (1, 0, -1, 2):
        print(a, *((main[:, 1][main[:, 0] == a] == b).sum() for b in (1, 0, -1, 2)))
    print("signed L,H change counts by sign(D), n, L both only, H both only, other change")
    for sign in (-1, 1):
        keep = np.sign(d) == sign
        print(sign, keep.sum(), *((keep & diff & (main[:, i] == 0)).sum() for i in range(2)),
              (keep & diff & (main != 0).all(1)).sum())
    summarize({
        "H2 .75 to 1.25 switches <.20": edge[:, 1],
        "H2 excess over neighboring intervals <.05": edge[:, 1]-avg(edge[:, [0, 2]]),
        ".25 to .75": edge[:, 0], "1.25 to 1.75": edge[:, 2],
        "any adjacent grid switch": edge.any(1),
        "L-H support change": diff,
        "L-H both": (y[:, 0] == 0).astype(float)-(y[:, 3] == 0),
        "sgn(D) x L-H both": np.sign(d)*((y[:, 0] == 0).astype(float)-(y[:, 3] == 0)),
        "L-H tie": tie[:, 0]-tie[:, 3],
        "L-H accuracy": acc[:, 0]-acc[:, 3],
        "V- vs V+ change": y[:, 10] != y[:, 11],
        "L-H change minus V change": diff.astype(float)-(y[:, 10] != y[:, 11]),
    })
    for value in (1, -1):
        mask = p == value
        summarize({f"L-H accuracy p={value}": (acc[:, 0]-acc[:, 3])[mask]})
    print("Gradient, moments, adaptive length controls. Ordered outcomes")
    summary = {}
    for name, i in [("V", 10), ("I", 12), ("G", 14), ("Z", 16), ("J", 18), ("S", 20)]:
        pair = y[:, i:i+2]
        changed = pair[:, 0] != pair[:, 1]
        match = directed(main, pair)
        print(name, "change", changed.sum(), "exact", match.sum(), "exact on observed L,H changes",
              (match & diff).sum(), "of", diff.sum(), "joint same as C", (pair == y[:, [8]]).all(1).sum())
        summary[name+" change"+(" <.05" if name in "GS" else "")] = changed
        summary[name+" exact L,H"+(" >.85" if name == "I" else "")] = match
        summary[name+" per-arm mismatch vs L,H"] = avg(main != pair)
    zflip, jflip = avg(main != y[:, 16:18]), avg(main != y[:, 18:20])
    summarize({**summary, "Z-J mismatch vs ordinary": zflip-jflip,
               "Z,J disagree per arm": avg(y[:, 16:18] != y[:, 18:20]),
               "Z-J both": avg(y[:, 16:18] == 0)-avg(y[:, 18:20] == 0)})
    if "alt" in z:
        repeat = z["alt_sectors"][..., 0]
        n = len(repeat)
        summarize({"alt per-arm agreements": avg(repeat == y[:n]),
                   "alt L,H joint agreement": directed(main[:n], repeat[:, PAIR]),
                   "alt L,H change": repeat[:, 0] != repeat[:, 3]})
        print("alt mismatches by arm", (repeat != y[:n]).sum(0))


def forecasting(z):
    print("\nH3. Prospective signed forecasts from T including optimizer history")
    y = z["sectors"][:, :, 0]
    f = z["pred"].astype(int)
    p = z["meta"][:, 3]
    grid = y[:, :8]
    truth, pred = grid[:, PAIR], f[0][:, PAIR]
    expected = pred[:, 0] != pred[:, 1]
    actual = truth[:, 0] != truth[:, 1]
    exact = directed(truth, pred)
    print("predicted changes, observed there, exact, observed outside", expected.sum(),
          (expected & actual).sum(), (expected & exact).sum(), (~expected & actual).sum(), "/", len(expected))
    print("predicted direction, n, observed exact, other switches, stay both, stay p")
    for mask, name in [(pred[:, 0] == 0, "L both"), (pred[:, 1] == 0, "H both"),
                       ((pred != 0).all(1), "other")]:
        ix = mask & expected
        print(name, ix.sum(), exact[ix].sum(), (actual[ix] & ~exact[ix]).sum(),
              (truth[ix] == 0).all(1).sum(), (truth[ix] == p[ix, None]).all(1).sum())
    summarize({"H3 radial grid >.85": avg(f[0, :, :8] == grid),
               "radial all 8 exact": directed(f[0, :, :8], grid), "L,H exact all": exact,
               "L,H predicted change": expected, "L,H observed change": actual})
    summarize({"H3 L,H exact on flagged >.25": exact[expected], "flagged change": actual[expected]})
    summarize({"unflagged change": actual[~expected]})
    contrast("H3 change lift flagged vs unflagged >.15", actual, expected)
    predictors = dict(zip(VARIANTS, f))
    predictors["initial signs"] = np.repeat(p[:, None], 8, axis=1)
    predictors["always both"] = np.zeros_like(grid)
    print("predictor grid hits, L,H joint hit, changes flagged, exact changes, L,H exact on radial flags")
    scores = {}
    for name, guess in predictors.items():
        score = avg(guess[:, :8] == grid)
        pair = guess[:, PAIR]
        switch = pair[:, 0] != pair[:, 1]
        right = directed(pair, truth)
        print(name, (guess[:, :8] == grid).sum(), right.sum(), switch.sum(), (switch & right).sum(),
              right[expected].sum())
        scores["grid "+name] = score
        if name != "radial":
            scores["radial minus "+name] = scores["grid radial"]-score
    summarize(scores)
    q, g, weak = np.moveaxis(z["probe"][:, :, :3], 2, 0)
    simple = {name: np.where(x > 0, 0, p[:, None]) for name, x in (("Q", q), ("whole", g), ("weak", weak))}
    print("static G>0 predicts both, else original strict side. hits/2N, joint, flagged, exact changes")
    for name, pair in simple.items():
        switch = pair[:, 0] != pair[:, 1]
        print(name, (pair == truth).sum(), directed(pair, truth).sum(), switch.sum(),
              (switch & directed(pair, truth)).sum())
    rows, target, sham = select(f[0, :, :8])
    main = grid[rows, target] != grid[rows, target+1]
    control = grid[rows, sham] != grid[rows, sham+1]
    hit = f[0, :, :8] == grid
    match = hit[rows, target] & hit[rows, target+1]
    print("target, sham grid indices", np.bincount(target, minlength=7), np.bincount(sham, minlength=7))
    print("N, exact signed, observed, sham", len(rows), match.sum(), main.sum(), control.sum())
    summarize({"target switch": main, "control switch": control,
               "H3 target-control >.12": main.astype(float)-control, "target exact direction": match})
    print("V controls signed forecast")
    vpred, vtruth = f[0, :, 10:12], y[:, 10:12]
    vflag = vpred[:, 0] != vpred[:, 1]
    summarize({"V radial per-arm hit": avg(vpred == vtruth),
               "V radial flags": vflag, "V radial joint exact": directed(vpred, vtruth),
               "zero-moment prediction for Z": avg(f[4][:, PAIR] == y[:, 16:18]),
               "ordinary prediction for Z": avg(pred == y[:, 16:18])})
    contrast("V lift", vtruth[:, 0] != vtruth[:, 1], vflag)


def stability(z):
    print("\nExploratory prediction contrasts. Compare sign at +16/+256 to the actual warmup algorithm.")
    g = z["probe"][:, :, 1]
    label = z["sectors"][:, :, 0]
    _, _, j, p, _ = z["meta"].T
    a = z["early"][np.arange(len(j)), :, :, j]*p[:, None, None]
    test = opposite(g)
    for name, i, k in [("L,H", 0, 3), ("V-,V+", 10, 11)]:
        if i == 10:
            test = opposite(z["vprobe"][:, :, 0])
        changed = label[:, i] != label[:, k]
        print(name, "predicted full gradient reversal at cut", test.sum(), "warm switches flagged, unflagged",
              changed[test].sum(), changed[~test].sum())
        for step, at in enumerate((1, 16, 256)):
            different = a[:, step, i]*a[:, step, k] < 0
            contrast(name+" +"+str(at)+" sign change lift", different, test)
        contrast(name+" warm algorithm change lift", changed, test)
        print(name, "warm changes after +1 both across, neither, and split")
        across = (a[:, 0, [i, k]] < 0).sum(1)
        for both in (2, 0, 1):
            print(both, (changed & (across == both)).sum(), "/", (across == both).sum())
    print("All E<0. A smaller at V+ is the negative-side fixed-neighbor prediction.")
    summarize({"V- A minus V+ A at +16": a[:, 1, 10]-a[:, 1, 11],
               "V- A minus V+ A at +256": a[:, 2, 10]-a[:, 2, 11],
               "V+ minus V- both": (label[:, 11] == 0).astype(float)-(label[:, 10] == 0),
               "Z - J change": (label[:, 16] != label[:, 17]).astype(float)-(label[:, 18] != label[:, 19]),
               "Z - main change": (label[:, 16] != label[:, 17]).astype(float)-(label[:, 0] != label[:, 3]),
               "Z - J bilateral L": (label[:, 16] == 0).astype(float)-(label[:, 18] == 0),
               "Z - J bilateral H": (label[:, 17] == 0).astype(float)-(label[:, 19] == 0)})
    print("Limit sign failures, seed, L/H index, A/B, u, predicted and actual")
    for k, name in [(0, "Q"), (1, "G")]:
        for row, arm in zip(*np.nonzero(z["probe"][:, :, k]*z["probe"][:, :, k+3] <= 0)):
            seed, _, j, p, _ = z["meta"][row]
            b, _, _, u = z["constants"][row, :4]
            print(name, seed, arm, p*z["state"][row, 0, j]/b, u, *z["probe"][row, arm, [k, k+3]])


def report(data):
    print("Paired start bootstrap, PCG64(902400), 10000 resamples, pointwise percentile 95%.")
    print("Degenerate intervals describe these starts only. Point estimates define the registered thresholds.")
    describe(data)
    immediate(data)
    actual(data)
    outcomes(data)
    forecasting(data)
    stability(data)


if __name__ == "__main__":
    report(dict(np.load(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("evidence.npz"))))
