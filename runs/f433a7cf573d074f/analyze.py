"""Paired comparisons for fixed bases, with binomial reference noise removed."""
import csv

import numpy as np

from az.model import NAMES, SAMPLE_OPS
from eliminate import LEVEL, MODES, LAYOUT, PER_LINE, SETUP
from study import AGES, DRAW, LAYOUTS, LEVELS, METHODS, PRIMARY, ROOT, digest, read_forecasts

PICK = np.array(PRIMARY)-1
NBOOT = 20000


def ci95(x):
    return np.quantile(x, [.025, .975], axis=0)


def resample(data, size, rng):
    """Apply stratified copy resampling to all budgets and arms with shared indices."""
    out = np.empty((NBOOT, data.shape[1]))
    offsets = np.arange(512)[:, None]*size
    for a in range(0, NBOOT, len(offsets)):
        r = min(len(offsets), NBOOT-a)
        indices = rng.integers(size, size=(r, size))+offsets[:r]
        counts = np.bincount(indices.ravel(), minlength=r*size)
        out[a:a+r] = (counts.reshape(r, size)/size) @ data
    return out


def fmt(v):
    return " ".join(f"{k:.4f}" for k in v)


def interval(x):
    return f"{x[0]:.3f}[{x[1]:.3f},{x[2]:.3f}]"


def compare(data, obs, group, rng, writer):
    ix = data["group"] == group
    n = 2.**data["logn"][ix]
    total, hit = obs["ref"][ix].sum((1, 3, 4, 5)).T
    np.testing.assert_array_equal(total, n)
    y = hit/n
    v = y*(1-y)*n/(n-1)
    s2 = v/n
    arm = data["both"][ix]
    controls = data["counters"][ix]
    pred, cost = arm[..., 0], arm[..., 1]
    cap = LEVEL*LEVELS
    err = pred-y[:, None, None]
    raw = err**2
    loss = raw-s2[:, None, None]
    full = v[:, None]/(cap//SAMPLE_OPS)
    actual = v[:, None, None]/np.maximum(1, cost//SAMPLE_OPS)
    dense = v[:, None]/(controls[:, :, 0, 2]//SAMPLE_OPS)
    sparse = v[:, None]/(cap//obs["sparse"][ix, None])
    draws = np.mean((obs["iid"][ix]-y[:, None, None])**2, axis=1)-s2[:, None]
    normalized = np.mean(loss[:, PICK]/full[:, PICK, None], axis=1)
    split = obs["ref"][ix, :, 1].sum((2, 3, 4))*2/n[:, None]
    split_risk = (pred[:, :, 0]-split[:, 0, None])*(pred[:, :, 0]-split[:, 1, None])
    idx = np.where(ix)[0]
    print(f"\n{group}    {len(idx)} models    ref N {int(n[0])}  accuracy range {y.min():.6f}–{y.max():.6f}")
    print("Reference RMS SE nominal / split estimate %.7f %.7f, mean p %.6f, SD %.6f" %
          (np.sqrt(s2.mean()), np.sqrt(np.mean((split[:, 0]-split[:, 1])**2)/4), y.mean(), y.std()))
    print("mean |error| vs assigning clean base %.6f, sparse iid MACs min/mean/max %.0f %.0f %.0f" %
          (np.mean(abs(y.reshape(6, -1)-accuracy(obs)[:6, None])),
           obs["sparse"][ix].min(), obs["sparse"][ix].mean(), obs["sparse"][ix].max()))
    print("Over cap by budget per control", dict((m, (cost[:, :, j] > cap).sum(0).tolist())
                                               for j, m in enumerate(METHODS) if np.any(cost[:, :, j] > cap)))
    print("Incomplete sweeps by mode", (controls[..., 0] != controls[..., 1]).sum((0, 1)))
    print("Per level   full 95%   actual 95%   corrected RMSE  bias  iid RMSE  mean charged  dense-ratio  sparse-iid-ratio  iid-check")
    size = DRAW[group]
    nm = len(METHODS)
    # Each column below is a raw sufficient statistic, averaged before taking the ratio.
    arrays = [loss, actual, full[:, :, None], dense[:, :, None], sparse[:, :, None], draws[:, :, None]]
    stacked = np.concatenate(arrays, axis=2)
    stats = np.column_stack([stacked.reshape(len(idx), -1), normalized])
    pooled = np.zeros((NBOOT+1, stats.shape[1]))
    rows = {}
    family = []
    for base in (*NAMES, "pool"):
        if base == "pool":
            sel = np.ones(len(idx), bool)
            means = pooled/6
        else:
            sel = data["base"][ix] == base
            assert sel.sum() == size
            means = np.vstack([stats[sel].mean(0), resample(stats[sel], size, rng)])
            pooled += means
        t = means[:, :-nm].reshape(len(means), 8, -1)
        L, A, B = t[:, :, :nm], t[:, :, nm:2*nm], t[:, :, 2*nm, None]
        rf, ra = L/B, L/A
        rat = np.stack([rf, ra], axis=-1)
        ranges = np.concatenate((rat[:1], ci95(rat[1:])), axis=0)
        rows[base] = ranges
        if base in ("example", "pool"):
            family.append(np.quantile(rat[1:, PICK, 0], 1-.05/16, axis=0))
        raw_mse = raw[sel].mean(0)
        bias = err[sel].mean(0)
        if base == "pool":
            for j in range(8):
                print(f"{j+1} {interval(ranges[:, j, 0, 0])} {interval(ranges[:, j, 0, 1])}",
                      f"{np.sqrt(L[0,j,0]):.6f} {bias[j,0]:+.6f} {np.sqrt(B[0,j,0]):.6f}",
                      f"{cost[:,j,0].mean():.0f} {L[0,j,0]/t[0,j,-3]:.3f} {L[0,j,0]/t[0,j,-2]:.3f}",
                      f"{t[0,j,-1]/B[0,j,0]:.3f}")
            print("Raw ratios", fmt(raw_mse[:, 0]/B[0, :, 0]))
            print("Split-product ratios", fmt(split_risk.mean(0)/B[0, :, 0]))
            mean_k = cost[:, :, 0].mean(0)//SAMPLE_OPS
            print("Repository mean-spend ratios (raw MSE)", fmt(raw_mse[:, 0]*mean_k/np.mean(y*(1-y))))
            print("Per-model dense costs, means", fmt(controls[:, :, 0, 2].mean(0)))
            print("Dense counterfactual above cap, counts", (controls[:, :, 0, 2] > cap).sum(0))
            print("Absolute error, 95th percentile", fmt(np.quantile(abs(err[:, :, 0]), .95, axis=0)))
            print("Fraction worse than a model's own expected full iid MSE", fmt((loss[:, :, 0] > full).mean(0)))
            print("Mean gate roots and pieces per line by n",
                  fmt((controls[:, :, 0, 3]/controls[:, :, 0, 0]).mean(0)),
                  fmt((controls[:, :, 0, 4]/controls[:, :, 0, 0]).mean(0)))
            print("Controls, full / spent ratios at 1 2 4 8, mean per-model full-cap normalized loss,")
            print("paired difference (exact − control), 95% interval, paired difference of pooled ratios, 95% interval")
            for m, method in enumerate(METHODS):
                delta = means[:, -nm]-means[:, -nm+m]
                paired = (rf[:, PICK, 0]-rf[:, PICK, m]).mean(1)
                print(f"{method:9}", fmt(rf[0, PICK, m]), "/", fmt(ra[0, PICK, m]),
                      f"{means[0,-nm+m]:.4f}", interval(np.r_[delta[0], ci95(delta[1:])]),
                      interval(np.r_[paired[0], ci95(paired[1:])]))
        for j, level in enumerate(LEVELS):
            for m, method in enumerate(METHODS):
                c = cost[sel, j, m]
                writer.writerow([group, base, method, int(cap[j]), int(sel.sum()), y[sel].mean(),
                                 c.min(), c.mean(), c.max(), int((c > cap[j]).sum()), bias[j, m],
                                 L[0, j, m], raw_mse[j, m], B[0, j, 0], A[0, j, m],
                                 *ranges[:, j, m, 0], *ranges[:, j, m, 1]])
    print("Fixed base full-cap 95% ratios n=1,2,4,8, then spent 95%")
    for base, estimates in rows.items():
        print(base, *(interval(estimates[:, j, 0, 0]) for j in PICK), "/",
              *(interval(estimates[:, j, 0, 1]) for j in PICK))
    if group == "low":
        for base in ("example", "pool"):
            q = rows[base][2, PICK, 0]
            print("Upper95 < 1 at both baselines", base, np.all(q < 1, axis=1).sum(), "/4")
    else:
        print("Pooled stress point < .8 full", np.sum(rows["pool"][0, PICK, 0, 0] < .8), "/4")
    for title, stat in (("point", 0), ("upper95", 2)):
        print("Fixed-base full ratios ≥1 at", title,
              [(b, n+1, round(float(rows[b][stat, n, 0, 0]), 3))
               for b in NAMES for n in range(8) if rows[b][stat, n, 0, 0] >= 1.])
    print("Diagnostic one-sided 95% Bonferroni upper limits across 16 comparisons, full then spent")
    for name, lim in zip(("example", "pool"), family):
        print(name, fmt(lim[:, 0]), "/", fmt(lim[:, 1]))


def accuracy(obs):
    total, hit = obs["ref"].sum((1, 3, 4, 5)).T
    return hit/total


def clean_table(data, obs):
    y = accuracy(obs)
    print("Clean, single observations. Base, reference ±95% binomial half-width, estimates n=1..8")
    for i, name in enumerate(NAMES):
        print(name, f"{y[i]:.7f} ±{1.96*np.sqrt(y[i]*(1-y[i])/2**24):.7f}",
              *(f"{x:.6f}" for x in data["both"][i, :, 0, 0]))


def layout(data, obs):
    y = accuracy(obs)
    print("\nAssignment and cost extensions, first 16 per base at each sigma")
    for group in DRAW:
        keep = data["group"][data["extra_ids"]] == group
        idx = data["extra_ids"][keep]
        target = y[idx]
        v = target*(1-target)/(1-2.**(-data["logn"][idx]))
        variance = v/2.**data["logn"][idx]
        extra = data["extra"][keep]
        print(group, "full-cap ratios n, chosen, mean other, worst other, eight alternative layouts")
        for a, n in enumerate(PRIMARY):
            other = extra[:, a*len(LAYOUTS):(a+1)*len(LAYOUTS)]
            arr = np.concatenate((data["both"][idx, n-1, 0:1], other), axis=1)
            mse = ((arr[..., 0]-target[:, None])**2-variance[:, None]).mean(0)
            r = mse*(n*LEVEL//SAMPLE_OPS)/v.mean()
            print(n, fmt([r[0], r[1:].mean(), r[1:].max()]), fmt(r[1:]))
        for n, ext in zip((16, 32), extra[:, -2:].transpose(1, 0, 2)):
            e = ext[:, 0]-target
            risk = np.mean(e**2-variance)
            b = (e**2-variance).reshape(6, -1).mean(1)*(n*LEVEL//SAMPLE_OPS)/v.reshape(6, -1).mean(1)
            print(n, "mean cost %.0f bias %+.6f full/spent %.4f %.4f by base" %
                  (ext[:, 1].mean(), e.mean(), risk*(n*LEVEL//SAMPLE_OPS)/v.mean(),
                   risk/np.mean(v/(ext[:, 1]//SAMPLE_OPS))), fmt(b))


def roles(data, obs):
    h = obs["ref"].sum(1)
    N = np.concatenate((h.sum((2, 3)), h[:, :, :, 1, :].sum(2), h.sum((3, 4))), axis=2)
    y = N[:, 1]/N[:, 0]
    p = data["conditional"]
    print("\nConditional n=8. Latest of three is T,S,M. Same cases with slot 10 latest. True class 1..10.")
    for group in DRAW:
        sel = data["group"] == group
        print(group, "mean observed", fmt(y[sel].mean(0)))
        print(group, "mean forecast", fmt(p[sel].mean(0)))
        print(group, "RMSE", fmt(np.mean((p[sel]-y[sel])**2, axis=0)**.5))
        for a, b, label in ((0, 3, "latest"), (3, 6, "slot10"), (6, 16, "answer")):
            actual = y[sel, a:b]
            residual = p[sel, a:b]-actual
            print(label, "R2 vs true within-model mean %.4f" %
                  (1-np.mean(residual**2)/np.mean((actual-actual.mean(1, keepdims=True))**2)))
    total = accuracy(obs)
    print("\nTraining transfer, ages in log2 sequences, 40 fresh noisy per age. p, full-cap ratios at 1 2 4 8")
    for age in AGES:
        sel = (data["group"] == f"age{age}") & (data["copy"] >= 0)
        true = total[sel]
        v = true*(1-true)/(1-2.**-21)
        arm = data["both"][sel][:, PICK]
        loss = (arm[..., 0]-true[:, None, None])**2-v[:, None, None]/2**21
        ratio = loss.mean(0)*((LEVELS[PICK]*LEVEL)//SAMPLE_OPS)[:, None]/v.mean()
        print(age, f"{true.mean():.5f}", "exact", fmt(ratio[:, 0]), "secant", fmt(ratio[:, -3]),
              "lattice", fmt(ratio[:, -2]), "H10 obs/forecast", fmt([y[sel, 5].mean(), p[sel, 5].mean()]))
    print("s2 clean terminal-record trajectory, observed and predicted")
    for age in AGES:
        i, = np.flatnonzero((data["group"] == f"age{age}") & (data["copy"] < 0) & (data["base"] == "s2"))
        se = np.sqrt(y[i, 5]*(1-y[i, 5])/N[i, 0, 5])
        print(age, f"{y[i,5]:.6f} ±{1.96*se:.6f} {p[i,5]:.6f}")
    print("\nReadout veto, matched row 8 sham. Clean base, unit, Rjj. H10 forecast and observed for original, veto, sham.")
    veto = np.flatnonzero(data["group"] == "veto")
    sham = np.flatnonzero(data["group"] == "sham")
    initial = np.array([np.flatnonzero((data["group"] == ("clean" if data["copy"][i] < 0 else "low")) &
                                       (data["base"] == data["base"][i]) & (data["copy"] == data["copy"][i]))[0]
                        for i in veto])
    from az.model import load
    for i, j, k in zip(initial, veto, sham):
        if data["copy"][i] >= 0:
            continue
        r = data["veto"][i]
        name = data["base"][i]
        print(name, r, f"{load(name).Wh[r,r]:.5f}", fmt(np.stack([p[[i,j,k], 5], y[[i,j,k], 5]], 1).ravel()))
    print("Effects of readout edits on first eight noisy copies, paired by model")
    keep = data["copy"][initial] >= 0
    rng = np.random.default_rng(2087300)
    for desc, true, pred in (("overall", total, data["both"][:, -1, 0, 0]), ("H10", y[:, 5], p[:, 5])):
        for what, a, b in (("veto-original", veto, initial), ("sham-original", sham, initial),
                           ("veto-sham", veto, sham)):
            d = (true[a]-true[b])[keep]
            f = (pred[a]-pred[b])[keep]
            reps = np.mean([resample(z[:, None], 8, rng) for z in d.reshape(6, 8)], axis=0)
            print(desc, what, "delta obs, 95%, pred", fmt([d.mean(), *ci95(reps[:, 0]), f.mean()]),
                  "RMSE %.5f, sign %d/%d, R2 vs zero change %.4f" %
                  (np.sqrt(np.mean((d-f)**2)), np.sum(np.sign(d) == np.sign(f)), len(d),
                   1-np.mean((d-f)**2)/np.mean(d**2)))
            if what == "veto-sham":
                print("by base obs", fmt(d.reshape(6,-1).mean(1)), "pred", fmt(f.reshape(6,-1).mean(1)))


def main():
    f = read_forecasts()
    with np.load(ROOT/"observed.npz") as z:
        obs = {k: z[k] for k in z.files}
    print("Forecast digest", digest(f), "layout", LAYOUT)
    print("Observed digest", digest(obs))
    print("Levels .9M × n, primary", PRIMARY, "setup", SETUP, "+", PER_LINE, "per line")
    print("Order", *NAMES, "serial groups (start,count,ref log2 N)")
    for group in dict.fromkeys(f["group"]):
        ids = np.flatnonzero(f["group"] == group)
        print(group, ids[0], len(ids), f["logn"][ids[0]])
    print(f"Reference inputs {np.sum(2**f['logn']):,}")
    print("Full = MSE / mean[v_i / floor(cap/2880)]. Spent uses each model's charge instead of cap.")
    print("v_i = r_i (1−r_i) N/(N−1), MSE subtracts mean[v_i/N]. Raw and split-product checks shown.")
    print("20,000 copy bootstraps paired across methods and budgets, stratified within the six fixed bases.")
    print("Dense-ratio changes exact MAC spend to dense. Sparse-iid changes baseline cost, keeps full cap.")
    print("iid-check compares eight independent nested iid batches per model to analytic full-cap iid.")
    print("Method order", *METHODS, "native counters order", *MODES)
    print("Incomplete across all cases", (f["counters"][..., 0] != f["counters"][..., 1]).sum((0, 1)))
    clean_table(f, obs)
    rng = np.random.default_rng(2085000)
    with (ROOT/"scores.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("group", "base", "method", "cap", "copies", "mean_truth", "min_ops", "mean_ops",
                         "max_ops", "overruns", "bias", "mse", "raw_mse", "iid_full_mse", "iid_spent_mse",
                         "ratio_full", "full_lo", "full_hi", "ratio_spent", "spent_lo", "spent_hi"))
        for group in DRAW:
            compare(f, obs, group, rng, writer)
    layout(f, obs)
    roles(f, obs)


if __name__ == "__main__":
    main()
