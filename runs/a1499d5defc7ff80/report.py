"""Summarize raw paired rows without running the network."""
import hashlib
import resource
import sys
import time

import numpy as np
import scipy
import torch

from experiment import (BOOT, BUDGETS, COPIES, DATA, DESIGNS, FIELDS, GAP, GROUPS, HERE, IID, LATIN,
                        MODES, N, NAMES, NOISE, PERM, RECHECK, REPS, SAMPLE_OPS, SIGMAS, STRATA,
                        TRUTH, digest, evaluate, load)

DRAWS = 10000
FIRST = np.cumsum(REPS)-REPS
BS = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), size=(DRAWS, len(NAMES)))
WEIGHTS = np.concatenate([np.ones_like(BS[:1]), BS]).astype(float)


def ci(v):
    if not np.isfinite(v).all():
        return f"NA({np.isnan(v).sum()} outside)"
    lo, hi = np.quantile(v[1:], [.025, .975])
    return f"{v[0]:.4f}[{lo:.4f},{hi:.4f}]"


def mean(w, data):
    return (w @ data.reshape(len(data), -1)).reshape(len(w), *data.shape[1:])


def mix(budget, cost, risk, wall):
    """Randomly choose a level per model. Interpolate losses, never predictions."""
    assert np.all(np.diff(cost, axis=-1) > 0)
    k = np.clip((cost < budget).sum(-1), 1, 7)
    i, j = np.indices(k.shape)
    a, b = cost[i,j,k-1], cost[i,j,k]
    f = (budget-a)/(b-a)
    z = (1-f)*risk[i,j,k-1] + f*risk[i,j,k]
    z[(f < 0) | (f > 1)] = np.nan
    v = np.arange(len(MODES))
    ms = 1000 * ((1-f[0])*wall[v,k[0]-1] + f[0]*wall[v,k[0]])
    return z, f[0]+k[0], ms


def paired(stats, w):
    g = mean(w, stats[:, 0])
    _, _, rv, m, s, f, bm, bs, bf, d2, align, *_ = g.T
    np.testing.assert_allclose(m-s, d2-2*align, atol=1e-13)
    return (f"{np.sqrt(rv[0]):.6f} {m[0]:.8f} {s[0]:.8f} {f[0]:.8f} "
            f"{bm[0]:+.6f} {bs[0]:+.6f} {bf[0]:+.6f} {ci(m/s)} {ci(f/s)} "
            f"{ci(1e6*(m-s))} {np.sqrt(d2[0]):.6f} {ci(align/d2)}")


def decomposition(x, mu, var, d):
    rep = x["out"][:, FIRST[d]:FIRST[d]+REPS[d], :, -1, 0]
    g, s = rep[:, 0, :2].T
    a, b = x["anchors"][:, d].T
    q = (a+b)/2
    context = (a-mu)*(b-mu)-var
    projection = (g-a)*(g-b)
    interaction = (g-a)*(b-mu)+(g-b)*(a-mu)
    total = (g-mu)**2-var
    np.testing.assert_allclose(projection+context+interaction, total, atol=1e-14)
    excess = (g-s)*(g+s-2*q)
    offset = 2*(g-s)*(q-mu)
    design_var = rep[:, :, 0].var(1, ddof=1).mean() if REPS[d] > 1 else 0
    risk = ((rep[:, :, 0]-mu[:, None])**2-var[:, None]).mean()
    return (f"{np.mean(g-q):+.6f} {np.mean(q-mu):+.6f} {np.sqrt(np.mean(((a-b)/2)**2)):.6f} "
            + " ".join(f"{np.mean(z)*1e6:+.3f}" for z in
                       (projection, context, interaction, total, excess, offset, excess+offset,
                        design_var, risk-design_var, risk)))


def matched(x, mu, var, weights, group):
    pvar = weights @ (var * N)
    baselines = [mean(weights, (x[k]-mu[:, None])**2-var[:, None]) for k in ("lat", "iid")]
    for d, design in enumerate(DESIGNS):
        rows = x["out"][:, FIRST[d]:FIRST[d]+REPS[d]]
        cost = mean(weights, rows[..., 1].mean(1))
        risk = mean(weights, ((rows[..., 0]-mu[:, None, None, None])**2).mean(1)-var[:, None, None])
        wall = x["wall"][:, d].mean(0)
        for ib, budget in enumerate(BUDGETS):
            loss, levels, ms = mix(budget, cost, risk, wall)
            iid = pvar/(budget//SAMPLE_OPS)
            m, s, f = loss.T/iid
            lat, sampled = (b[:, ib]/iid for b in baselines)
            print(f"{group} {design} {budget} {iid[0]*1e6:.3f}", *(f"{l:.2f}" for l in levels),
                  ci(m), ci(s), ci(f), ci(m/s), ci(lat), f"{sampled[0]:.4f}", *(f"{t:.3f}" for t in ms))
        if group == "all":
            for n in range(8):
                ops = cost[0, :, n]
                mse = risk[0, :, n]
                ratio = mse * (ops//SAMPLE_OPS)/pvar[0]
                print(f"level {design} {n+1}", *(f"{y:.0f}" for y in ops), *(f"{z:.5f}" for z in ratio))


def summarize(sigma, allrows):
    print(f"\nSIGMA {sigma:.3f}")
    groups = []
    for k, label in enumerate((*NAMES, "all")):
        sl = slice(k, k+1) if label != "all" else slice(None)
        sel = np.arange(len(NAMES)*COPIES).reshape(-1, COPIES)[sl].ravel()
        x = {name: a[sel] for name, a in allrows.items()}
        w = WEIGHTS[:, sl].reshape(DRAWS+1, -1)/len(sel)
        mu = x["hits"].sum(1)/N
        var = mu*(1-mu)/(N-1)
        groups.append((label, x, w, mu, var))
    print("Gaussian reference base mean min max RMS_SE split_half_difference_RMS/2")
    for name, x, w, mu, var in groups:
        half = (x["hits"][:, 0]-x["hits"][:, 1])/N
        print(name, *(f"{z:.7f}" for z in (mu.mean(), mu.min(), mu.max(), np.sqrt(var.mean()),
                                              np.sqrt(np.mean(half**2)))))
    print("Conditional true law | base twin_SE MSE_G MSE_S MSE_F bias_G bias_S bias_F G/S F/S 1e6*(G-S) "
          "rms_delta alignment")
    for name, x, w, mu, var in groups:
        print(name, paired(x["stats"], w))
    _, x, w, mu, var = groups[-1]
    print("Conditional groups | columns", " ".join(FIELDS),
          "| all except weight conditional on group; alignment column is numerator")
    for j, g in enumerate(GROUPS):
        z = x["stats"][:, j].mean(0)
        print(g, f"{z[0]:.7f}", *(f"{r:.9g}" for r in z[1:]/z[0]))
        if j in (1, 2):
            print(g, "paired G/S", ci((w @ x["stats"][:, j, 3])/(w @ x["stats"][:, j, 4])))
    overall = x["stats"][:, 0]
    np.testing.assert_allclose(overall[:, 4], overall[:, 11:14].sum(1), atol=1e-12)
    idx = np.arange(len(overview := x["rerun"])) % COPIES < 4
    assert np.isfinite(overview[idx]).all() and np.isnan(overview[~idx]).all()
    for tag, score in (("first", overall[idx]), ("rerun", overview[idx])):
        stats = score.mean(0)
        print("decisive check", tag, "24 copies MSE_G/S/F", *stats[3:6], "G/S", stats[3]/stats[4],
              "F/S", stats[5]/stats[4])
    print("n8 decomposition | first layout per copy: G projectionBias contextBias twinAggregateSE "
          "1e6*(projMSE ctxMSE twiceCross totalMSE G-S_proj G-S_cross G-S_total); "
          "all layouts 1e6*(placementVariance systematicMSE expectedMSE)")
    for name, x, w, mu, var in groups:
        for d, design in enumerate(DESIGNS):
            print(name, design, decomposition(x, mu, var, d))
    print("Equal expected work | base design ops 1e6*iidMSE blended_n_G/S/F G/iid S/iid F/iid G/S lattice/iid "
          "empiricalIID/iid warm_ms_G/S/F")
    print("level | design n actual_mean_ops_G/S/F risk_vs_iid_at_own_cost_G/S/F")
    for name, x, w, mu, var in groups:
        matched(x, mu, var, w, name)
    print("Mean setup ms for full n8 original (cached), relabel, law", *(1000*x["setup"].mean(0)))
    print("Mean warm ms across budgets per model: lattice", *(1000*x["lattice_wall"].mean(0)),
          "iid", *(1000*x["iid_wall"].mean(0)))


def header():
    print("gap-control", HERE.name, "source plus weights sha256", digest())
    print("Base commit 216e425e4713c26538668239e0f5a7ccf2530784, data/models.npz sha256",
          hashlib.sha256((DATA/"models.npz").read_bytes()).hexdigest())
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__, "torch",
          torch.__version__, "CPU float64 OMP=2 OPENBLAS=1 CUDA hidden")
    print("Bases", *NAMES, "noisy copies per base/sigma", COPIES, "sigmas", SIGMAS,
          "shared noise directions seed", NOISE, "+ base index, all 432 weights independent")
    print("i=48*base+copy zero-based. NumPy default_rng [root,i] for permutation", PERM, "Latin", LATIN,
          "and independent rerun", RECHECK, "(first four copies/base). [root,i,d] for gap", GAP,
          "[root,i,sigmaIndex] for Gaussian reference", TRUTH, "and empirical iid", IID)
    print("Fixed layouts", list(zip(DESIGNS, REPS)), "per copy paired across modes and sigma. "
          "Original = race_local.faces. Relabel = uniform position permutation. Law = independent Latin "
          "strata of T, excess and lower values within side/pair, each free slot once at n8. "
          "Each layout scores separately. Prefix n=1..8. Existing results development only. No fitting or advice.")
    print("Reference", N, "Gaussian inputs/model, q=second-largest. Subtract p_hat*(1-p_hat)/(N-1) from "
          "MSE, iid variance=N times this divided by floor(ops/2880). Twin gap references randomize",
          STRATA, "strata per bin [0,.04,.15,.5,inf] in CDF(D), D exponential rate 3. "
          "Cross-multiply residuals against independent twins to debias, gap SE from squared half-difference.")
    print("G=local mean derivative, S=secant, F=frozen. delta=G-S. Alignment=E[(truth-S)delta]/E[delta^2], "
          "G improves iff >0.5. Inspect/skip decompose S squared error before/after stopping. "
          "Unlocked is diagnostic S at every knot, carrying the .5 decision into the tail.")
    print("Ops per local estimate 36000 setup, 3040/tie, 410/active interval, 256/recurrent multiply, "
          "64 per step + 20/crossing G, 32/step S,F. Add 100 setup +13/face relabel, 1200/face law "
          "(648 slope, 100 transforms, 200 inverse beta allowance, 252 strata and layout). "
          "Lattice 3000/node incl 12 special functions; cached CDF grid setup excluded per repo convention. "
          "Wall for gap predictors excludes context setup, includes tie/interval evaluation and reduction. "
          "No cache of per-model answers. Warm lattice and iid timings include their full calls.")
    print("Matched mean ops use random choice of adjacent n levels, probability calibrated from mean work alone "
          "within each reported group; interpolate losses, never predictions. Pooled calibration separate. "
          "Brackets pointwise percentile 95% from", DRAWS, "bootstraps (seed", BOOT,
          ") of paired copies within fixed bases, including placements and references, recalibrating n. "
          "Negative debiased components possible. Exploratory: unlocked, decomposition and iid timing check.")
    print("Checks on clean example: original prefix equivalence, tie mass and all 720 families per side, "
          "label order, CPU vs torch. Checked per copy: direct secant replay, unchanged gates, loss identities, "
          "exact lattice work. No excluded evaluation models. Rerun NaNs reserved for unselected copies.")


def main():
    header()
    if "--check" in sys.argv:
        sample = evaluate(load("example"), 0x420, 0)
        rows = {k: np.tile(np.asarray(a)[None], (len(NAMES)*COPIES,) + (1,)*np.ndim(a))
                for k, a in sample.items()}
        rows["rerun"][np.arange(len(rows["hits"])) % COPIES >= 4] = np.nan
        summarize(0, rows)
        return
    raw = []
    for name in NAMES:
        with np.load(HERE/(name+".npz")) as z:
            assert z["digest"] == digest()
            print("Cost", name, "CPU_s wall_s peak_KiB", *z["total"], "local/lattice cold_s", *z["cold"],
                  "CPU_s predictors,controls,gap_ref,Gaussian_ref", *z["cpu"].sum(0))
            raw.append({k: z[k] for k in z.files if k not in ("digest", "cold", "total")})
    for s, sigma in enumerate(SIGMAS):
        summarize(sigma, {k: np.concatenate([d[k][s::2] for d in raw]) for k in raw[0]})
    print("Summary CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    main()
