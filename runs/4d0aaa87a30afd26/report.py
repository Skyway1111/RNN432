"""Conditional event and equal-mean-work estimates. All intervals resample directions within bases."""
import hashlib
import resource
import sys
import time

import numpy as np
import scipy
import torch

from events import FIELDS, GROUPS, STRATA
from trial import (BOOT, BUDGETS, CHECK, COPIES, DATA, GAP, HERE, IID, LAYOUT, METHODS, N, NAMES,
                   NOISE, RANDOM, REPLAY, REPS, SAMPLE_OPS, SIGMAS, TRUTH, digest, evaluate, load, noisy)

DRAWS = 32 if "--check" in sys.argv else 10000


def ci(v):
    if not np.isfinite(v).all():
        return f"{v[0]:.4f}[undefined:{np.count_nonzero(~np.isfinite(v))}]"
    a, b = np.quantile(v[1:], [.025, .975])
    return f"{v[0]:.4f}[{a:.4f},{b:.4f}]"


def show(*values):
    return " ".join(ci(v) for v in values)


def mean(w, x):
    return (w @ x.reshape(len(x), -1)).reshape(len(w), *x.shape[1:])


def mix(cost, risk, budget):
    """Random choice between levels calibrated on mean work alone. Never interpolate estimates."""
    assert (np.diff(cost, axis=-1) > 0).all()
    top = (cost < budget).sum(-1)
    assert (top >= 1).all() and (top < cost.shape[-1]).all()
    i, j = np.indices(top.shape)
    share = (budget-cost[i,j,top-1])/(cost[i,j,top]-cost[i,j,top-1])
    assert ((share >= 0) & (share <= 1)).all()
    return (1-share)*risk[i,j,top-1]+share*risk[i,j,top], top+share


def conditional(name, w, x):
    a = mean(w, x["stats"])
    g = {key: dict(zip(FIELDS, data.T)) for key, data in zip(GROUPS, a.transpose(1, 0, 2))}
    row = g["all"]
    s, t, r, m, o, full = [row["mse"+k] for k in METHODS]
    print("C", name, f'{np.sqrt(row["var"][0]):.6f}', show(*(1000*row["bias"+k] for k in METHODS)))
    print("CM", name, show(*(1000*row["mse"+k] for k in METHODS)))
    print("CR", name, show(t/s, r/s, m/s, o/s, full/s, t/r, t/m, t/o,
                           (s-t)/(s-r), 1e3*(s-t), 1e3*((s-t)-1.5*(s-r))))
    init, warn, clear = g["W0"], g["warn"], g["clear"]
    dem, run, last = g["demote"], g["runner"], g["lost50"]
    def bias(h):
        return h["biasS"]/h["mass"]
    print("E", name, show(init["mass"], bias(init), bias(warn), bias(clear), bias(warn)-bias(clear),
                          bias(last), bias(dem), bias(run), bias(dem)-bias(run)))
    lost, old = init["biasS"], init["toOld"]
    print("K", name, show(*(init[k]/lost for k in ("toP", "toR", "toOther", "toMate", "toOld")),
                          old/dem["biasS"], init["pairRestore"]/lost, init["fullRestore"]/lost))
    print("F", name, show(warn["mass"]/init["mass"], warn["biasS"]/lost, warn["leaves"]/warn["mass"],
                          warn["leaves"]/init["leaves"], init["comesBack"]/init["leaves"],
                          *(warn[k]/warn["biasS"] for k in ("hitW", "hitM", "hitO")),
                          (warn["hitW"]-warn["hitM"])/warn["biasS"]))
    print("P", name, show(*(init[k]/old for k in ("oldR", "oldLast", "oldPair", "oldFull",
                                                  "drift", "interaction", "gateP", "suffix", "swapDelta"))))
    if name == "all":
        print("Event | group mass biasS biasW biasA MSE_S MSE_W MSE_R MSE_M MSE_O MSE_A "
              "D-loss-to-p,r,other,old (W0 parts only) knotLeave knotReturn")
        for label, z in g.items():
            keys = ["biasS", "biasW", "biasA", *("mse"+k for k in METHODS), "toP", "toR", "toOther",
                    "toOld", "leaves", "comesBack"]
            print("Event", label, f'{z["mass"][0]:.6f}', *(f'{z[k][0]/z["mass"][0]:.7f}' for k in keys))
        sel = np.arange(len(x["stats"])) % COPIES < CHECK
        assert np.isfinite(x["again"][sel]).all() and np.isnan(x["again"][~sel]).all()
        for tag, data in (("first", x["stats"][sel]), ("independent", x["again"][sel])):
            row = data.mean(0)
            c = dict(zip(FIELDS, row[0]))
            f = dict(zip(FIELDS, row[GROUPS.index("W0")]))
            print("Gap replay", tag, sel.sum(), "MSE", *(f'{c["mse"+k]:.7f}' for k in METHODS),
                  "old-pair restore", f["oldPair"]/f["toOld"], "swapDelta", f["swapDelta"]/f["toOld"])


def population(name, w, x):
    mu = x["hits"].sum(1)/N
    noise = mu*(1-mu)/(N-1)
    print("T", name, f"{mu.mean():.7f} {mu.min():.7f} {mu.max():.7f} {np.sqrt(noise.mean()):.7f}",
          f'{np.sqrt(np.mean(((x["hits"][:,0]-x["hits"][:,1])/N)**2)):.7f}')
    pvar = w @ (noise*N)
    control = [w @ ((x[k]-mu[:, None])**2-noise[:, None]) for k in ("lat", "iid")]
    cost = mean(w, x["cost"])
    risk = mean(w, x["var"]+(x["avg"]-mu[:, None, None])**2-noise[:, None, None])
    for j, budget in enumerate(BUDGETS):
        loss, levels = mix(cost, risk, budget)
        iid = pvar/(budget//SAMPLE_OPS)
        s, t, r, m, o, a = loss.T
        lat, empirical = [v[:, j] for v in control]
        print("B", name, budget, f"{1e6*iid[0]:.4f}", *(f"{v:.3f}" for v in levels[0]),
              show(*(loss.T/iid), lat/iid, empirical/iid))
        print("BR", name, budget, show(t/s, t/r, t/m, t/o, t/a, t/lat))
        if budget == BUDGETS[1]:
            same = mix(np.broadcast_to(cost[:, 1:2], cost.shape), risk, budget)[0][:, 0]
            print("BA", name, show(t/same, same/s, risk[:, 1, 7]/risk[:, 0, 7]))
    print("N8", name, *(f"{v:.0f}" for v in cost[0,:,7]),
          *(f"{v:.3f}" for v in 1e6*risk[0,:,7]), f'{1000*x["setup"].mean():.4f}',
          *(f"{v:.4f}" for v in 1000*x["warm"].mean(0)))
    s, t = x["n8"][:, :2].T
    q = x["anchor"].mean(1)
    proj = (t-s)*(s+t-2*q)
    offset = 2*(t-s)*(q-mu)
    np.testing.assert_allclose(proj+offset, (t-mu)**2-(s-mu)**2, atol=1e-14)
    print("D", name, show(*(1e6*(w @ v) for v in (proj, offset, proj+offset))))
    if name == "all":
        print("Grid | n mean ops by method | expected MSE x 1e6 by method")
        for j in range(cost.shape[-1]):
            print("Grid", j+1, *(f"{v:.0f}" for v in cost[0,:,j]), *(f"{v:.4f}" for v in 1e6*risk[0,:,j]))
        print("Warm mean ms by budget lattice", 1e3*x["lattice_wall"].mean(0), "empirical iid",
              1e3*x["iid_wall"].mean(0))


def summarize(sigma, raw, weight):
    print("\nSigma", sigma, "method order", *METHODS, "then lattice and empirical iid for B")
    print("C | base twin_SE bias x1000 per method. CM | conditional MSE x1000 per method.")
    print("CR | W/S R/S M/S O/S A/S W/R W/M W/O (S-W)/(S-R) 1e3*(S-W) 1e3*((S-W)-1.5*(S-R))")
    print("E | W0 mass, S bias given W0, warned, clear, warned-clear, lost50, demotion, runner, demotion-runner")
    print("K | D-loss shares to max, third, lower, mate, old pair, old within demotions, "
          "pair/full restorations on all losses")
    print("F | warned fraction W0, warned fraction D-loss, knot-departure precision and recall, return given exit, "
          "challenger accuracy W/M/O and W-M on warned D-loss")
    print("P | conditional on old pair D-loss: k=r, p=9, pair/full restorations, mean q-k logit drift C, "
          "interaction I, record gate part, suffix part, C-I=dB (positive iff interaction more harmful)")
    print("T | Gaussian reference mean/min/max RMS_SE split_half_difference_RMS/2")
    print("B | base ops 1e6*iidMSE blended levels per method, MSE/iid by method, lattice/iid, empiricalIID/iid")
    print("BR | W/S W/R W/M W/O W/A W/lattice. BA | 4.32M W/S_same_levels, S_same_levels/S, n8 W/S")
    print("N8 | mean charged work by method, 1e6*MSE by method, setup ms per n8, online n8 warm ms per method")
    print("D | first n8 layout, change W minus S in 1e6*MSE: projection, cross with context, total")
    for b, name in enumerate((*NAMES, "all")):
        sl = slice(None) if name == "all" else slice(b, b+1)
        select = np.arange(len(NAMES)*COPIES).reshape(-1, COPIES)[sl].ravel()
        x = {k: a[select] for k, a in raw.items()}
        w = weight[:, sl].reshape(DRAWS+1, -1)/len(select)
        conditional(name, w, x)
        population(name, w, x)


def header():
    print("winner-recheck", HERE.name, "f8c1ec11f4931f59763e7967cc2545ec6df5f40d, frozen code + data", digest())
    print("data/models.npz sha256", hashlib.sha256((DATA/"models.npz").read_bytes()).hexdigest())
    print(sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__, "torch", torch.__version__,
          "float64 CPU OMP=2 OPENBLAS=1 CUDA hidden")
    print("Fixed 432-weight bases", *NAMES, COPIES, "Gaussian weight directions/base shared at", SIGMAS,
          "az.model.noisy seed", NOISE, "+base. Prior run 6358371 and existing results development only.")
    print("NumPy PCG64 [root,i], i=96*base+copy zero based. Latin", LAYOUT, "R keys", RANDOM, "gap", GAP,
          "gap repeat", REPLAY, "first", CHECK, "copies/base/sigma. [root,i,sigmaIndex] Gaussian", TRUTH,
          "empirical iid", IID, "bootstrap", BOOT)
    print(REPS, "independent pairs of Latin blocks per direction shared across sigma. "
          "Each block permutes all eight remaining positions independently within each side and unordered pair. "
          "Independent 8-strata columns for Beta(8,3) CDF(T), exponential excess and 7 truncated CDFs. "
          "First n=1..16 levels per pair and side. Both orientations. Lower:upper mass 2:1. No fitting or advice.")
    print("Knots 0,.04,.15,.5, shifted by race.increments. S stops on first win. A reads every knot on every line. "
          "W0 means q wins at zero. c is tie mate. For each W0 use logit increments dl in opposite .04 opening. "
          "W ranks max over j!=q of l0_j-l0_q+3.75*(dl_swap(j)-dl_c), swap q,c. R random. M tie runner-up "
          "minus q. O like M, excluding c. Recheck all knots for highest 1/8 rounded half up per side and "
          "min(p,q), keeping S elsewhere. W/R/M/O have identical extra knot charges per layout and level.")
    print("Charged ops: 36000 setup, 3040 per tie + 1200 Latin generation and input increments. "
          "Per interval 410 + 32/active step + 256/recurrent step after first moving input. "
          "Selective adds 216 and 96/W0 for W or 48/W0 R,M,O including scores and ranking. "
          "Warm n8 excludes layout generation, reported separately. Lattice 3000/node with cached grid setup "
          "outside arithmetic charge. iid 2880/pass. Dense replay checks all predictions vs online n8 and S vs "
          "the library each model. .npz stores moments over layouts and base-level times including verification.")
    print("Conditional first n8 layout. Independent twin randomized stratified D integrals, true Exp(3) quantiles,",
          STRATA, "samples per bin incl tail. Cross-product of residuals removes reference noise. "
          "Twin SE = RMS half difference. Bias = estimate minus reference. Population truth", N,
          "independent Gaussian inputs per model, subtract p_hat*(1-p_hat)/(N-1) from MSE. Analytic iid = N times "
          "that correction divided by floor(ops/2880). Expected single-layout losses, no free averaging. "
          "Match mean work by mixing losses at adjacent n using mean costs only, recalibrated per group and draw.")
    print("p,q,r=max,second,third positions. Demotion q<p, runner q>p. D-loss = W0 and true D prediction k!=q. "
          "Old pair = q<p and k<p. Shrink the transformed p-q gap to 1/4 with ranks unchanged. Pair restore = q>k "
          "in logits after shrink, full = q wins. dA=original minus shrunk q-k margin. dB same after swapping q,k "
          "inputs only. C=(dA+dB)/2, I=(dA-dB)/2. With u height difference of post-p state and J suffix secant "
          "row for q-k, I_record=(JA+JB)(uA-uB)/4, I_suffix=(JA-JB)(uA+uB)/4. Identity checked per old loss. "
          "Raw logit units, conditional on A losses. Return means a later knot regains q after leaving.")
    print("Pointwise 95% bootstrap intervals,", DRAWS, "paired resamples within fixed bases over directions, "
          "including layouts and references. No multiplicity or between-base inference. No exclusions. "
          "Unselected replay rows stored as NaNs. Event decompositions and n8 projection split exploratory.")


def main():
    header()
    if "--check" in sys.argv:
        dev = noisy(load("s1"), .004, 1, 900733)[0]
        sample = evaluate(dev, 989818, 0, smoke=True)
        data = {k: np.repeat(np.asarray(a)[None], len(NAMES)*COPIES, axis=0) for k, a in sample.items()}
        data["again"][np.arange(len(data["again"])) % COPIES >= CHECK] = np.nan
        raw = [data]
    else:
        raw = []
        for name in NAMES:
            with np.load(HERE/(name+".npz")) as z:
                assert z["digest"] == digest()
                print("Cost", name, "CPU_s wall_s peak_KiB", *z["total"], "lattice cold s", z["cold"],
                      "CPU_s predictors,controls,gap,truth", *z["cpu"].sum(0))
                raw.append({k: z[k] for k in z.files if k not in ("digest", "cold", "total")})
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), size=(DRAWS, len(NAMES)))
    weights = np.concatenate([np.ones_like(bs[:1]), bs]).astype(float)
    for s, sigma in enumerate(SIGMAS):
        stride = slice(None) if "--check" in sys.argv else slice(s, None, 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            summarize(sigma, {k: np.concatenate([d[k][stride] for d in raw]) for k in raw[0]}, weights)
    print("Report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    main()
