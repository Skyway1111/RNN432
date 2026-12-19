"""Cluster bootstrap over directions within each fixed base, paired across methods and noise."""
import hashlib
import resource
import sys
import time

import numpy as np
import scipy
import torch

import estimate as est
from measure import ARMS, FIELDS, GROUPS, SELECTORS, TARGETS
from trial import (BOOT, COPIES, DATA, HERE, N, NAMES, NOISE, SAMPLE, SIGMAS, digest)

B = 10000


def ci(a):
    if not np.isfinite(a).all():
        return f"{a[0]:.5f}[undef draws={np.count_nonzero(~np.isfinite(a))}]"
    lo, hi = np.quantile(a[1:], [.025, .975])
    return f"{a[0]:.5f}[{lo:.5f},{hi:.5f}]"


def show(*args):
    return " ".join(map(ci, args))


def mean(w, v):
    return (w @ v.reshape(len(v), -1)).reshape(len(w), *v.shape[1:])


def ratios(d, *fields):
    return [d[field]/d["rows"] for field in fields]


def register(tag, claims):
    for name, margin in claims.items():
        print("Call", tag, name, "PASS" if margin[0] > 0 else "MISS", ci(margin))


def mechanism(name, raw, weights):
    # Counts are totals, not averages. Keep uncertain denominators inside each draw.
    n, err = (weights @ raw["raw"]).T
    sel = mean(weights, raw["select"])
    obs = mean(weights, raw["outcome"])
    det = {key: dict(zip(TARGETS, a.T)) for key, a in zip(SELECTORS, sel.transpose(1, 0, 2))}
    grp = {key: dict(zip(FIELDS, a.T)) for key, a in zip(GROUPS, obs.transpose(1, 0, 2))}
    base, w, a, o, e = det["none"], det["W"], det["A"], grp["O"], grp["E"]
    assert np.array_equal(w["E"], grp["WE"]["rows"])
    assert np.array_equal(e["rows"], base["E"])
    print("Counts", name, int(n[0]), int(err[0]), *(int(base[k][0]) for k in TARGETS),
          int(grp["tiePair"]["rows"][0]))
    print("Rates", name, show(err/n, base["rows"]/n, o["rows"]/err, 1e6*e["rows"]/n,
                              e["rows"]/o["rows"], e["rows"]/err, base["tieE"]/e["rows"],
                              grp["tiePair"]["rows"]/base["tieO"]))
    for key in SELECTORS[:-1]:
        if name != "all" and key not in ("W", "A"):
            continue
        z = det[key]
        fp = z["rows"]-z["E"]
        print("Detect", name, key, *(int(z[k][0]) for k in TARGETS),
              show(z["rows"]/n, z["rows"]/base["rows"], z["E"]/z["rows"], z["E"]/base["E"],
                   fp/(n-base["E"]), fp/(base["rows"]-base["E"]), z["wrong"]/z["rows"],
                   z["O"]/base["O"], z["tieE"]/base["tieE"], z["preE"]/base["preE"]))
    for key in ("W", "A"):
        x, fixes, good = (grp[key+s] for s in ("", "wrong", "right"))
        net = x["G"]-x["right"]
        print("Policy", name, key, int(fixes["G"][0]), int((good["rows"]-good["G"])[0]),
              show(1e6*fixes["G"]/n, 1e6*(good["rows"]-good["G"])/n, 1e6*net/n,
                   1e6*(x["G"]-x["sham"])/n, (err-net)/n,
                   1-grp[key+"O"]["G"]/base["O"], 1-grp[key+"E"]["G"]/base["E"],
                   fixes["G"]/x["rows"], x["G"]/x["rows"]))
    for key in ("O", "E", "tiePair", "singleO", "signO", "signHitO", "signMissO"):
        if name != "all" and key not in ("O", "E"):
            continue
        z = grp[key]
        print("Bend", name, key, int(z["rows"][0]), show(*ratios(z, "rankHit", "single", "signRows"),
              z["signRight"]/z["signRows"], 1-z["sseJ"]/z["normJ"], *ratios(z, "maeJ", "J", "Jhat",
              "nearExact", "active", "marginUp"), 1-z["sseG"]/z["normG"]))
    for key in ("E", "WE", "unwarnedE", "tiePair", "preE", "atE", "postE", "singleE", "multiE",
                "rankHitE", "rankMissE", "WO", "O"):
        if name != "all" and key != "E":
            continue
        z = grp[key]
        print("Site", name, key, int(z["rows"][0]),
              show(*ratios(z, "positive", "peakPre", "peakAt", "peakPost", "predPre", "predAt", "predPost",
                           "match", "matchTime", "matchUnit", "matchNear", "matchLocal", "matchScaled",
                           "switch"), (z["match"]-z["matchNear"])/z["rows"]))
    for key in GROUPS:
        if name != "all" and key not in ("O", "E", "W", "tiePair"):
            continue
        z = grp[key]
        print("Arm", name, key, int(z["rows"][0]), show(*ratios(z, "right", *ARMS)))
        if key in ("O", "E", "tiePair", "tieO", "WO", "WE"):
            print("Pair", name, key, show(*ratios(z, *("pair_"+k for k in ARMS))))
        if key in ("O", "E", "W", "A", "WO", "WE", "singleE", "multiE", "tiePair", "preE"):
            print("Contrast", name, key, show(*((z["G"]-z[j])/z["rows"] for j in ARMS[1:])))
    if name == "all":
        e0 = e["rows"]
        register("global", {
            "W_precision-.10": w["E"]/w["rows"]-.10,
            "W_recall-.25": w["E"]/e0-.25,
            **{"W_recall-1.5*"+k: (w["E"]-1.5*det[k]["E"])/e0 for k in SELECTORS[2:-1]},
            "precision_W-A": w["E"]/w["rows"]-a["E"]/a["rows"],
            "signO-.65": o["signRight"]/o["signRows"]-.65,
            "matchE-.55": e["match"]/e0-.55,
            "matchE-near-.08": (e["match"]-e["matchNear"])/e0-.08,
            "GE-.55": e["G"]/e0-.55,
            "GE-local-.10": (e["G"]-e["local"])/e0-.10,
            "GE-sham-.30": (e["G"]-e["sham"])/e0-.30,
            "netW_perMillion": 1e6*(grp["W"]["G"]-grp["W"]["right"])/n,
            "W-sham_perMillion": 1e6*(grp["W"]["G"]-grp["W"]["sham"])/n,
            "residualO-.90": .1-grp["WO"]["G"]/o["rows"]})
    else:
        sites = raw["sites"].sum(0)
        top = np.argsort(-sites[0], kind="stable")[:5]
        print("Top", name, *(f"{i//16},{i%16}=" + "/".join(map(str, sites[:, i])) for i in top))


def mix(work, risk, budget):
    """Expected loss of a randomized prefix, with interpolation using only mean costs."""
    j = (work < budget).sum(2)
    assert np.all((j > 0) & (j < work.shape[2]))
    row, m = np.indices(j.shape)
    a, b = (row, m, j-1), (row, m, j)
    p = (budget-work[a])/(work[b]-work[a])
    return risk[a]*(1-p)+risk[b]*p, j+p


def estimation(name, raw, weights):
    w = weights/weights.sum(1, keepdims=True)
    mu = raw["hits"].sum(1)/est.N_REF
    noise = mu*(1-mu)/(est.N_REF-1)
    err = raw["avg"]-mu[:, None, None]
    mse = mean(w, err**2+raw["var"]-noise[:, None, None])
    cost = mean(w, raw["work"])
    bias = mean(w, err)
    iid_cost = (w @ raw["iid_work"])/(w @ raw["iid_n"])+est.IID_LINE
    iid_var = w @ (mu*(est.MASS-mu)+noise)
    zero = w @ (mu**2-noise)
    print("Reference", name, len(mu), int(raw["hits"].sum()), f"mean_pm={1e6*mu.mean():.5f}",
          f"rmsNoise_pm={1e6*np.sqrt(noise.mean()):.5f}",
          f"split_pm={1e6*np.sqrt(np.mean(np.diff(raw['hits'],axis=1)**2))/est.N_REF:.5f}",
          f"iid_ops={iid_cost[0]:.1f}")
    for budget in est.BUDGETS:
        risk, levels = mix(cost, mse, budget)
        avg = mix(cost, bias, budget)[0]
        iid = iid_var*iid_cost/(budget-est.SETUP)
        gate, near, secant, latin, lattice = risk.T
        print("MSE", name, budget, f"{1e12*iid[0]:.4f}", *(f"{v:.4f}" for v in levels[0]),
              show(*(risk.T/iid), zero/iid))
        print("Bias_pm", name, budget, show(*(1e6*avg.T)))
        print("Ratio", name, budget, show(gate/secant, gate/lattice, gate/near, gate/latin, gate/zero))
        if name == "all":
            register(str(budget), {"no_joint_win": np.maximum(gate/secant, gate/lattice)-1})
            for part in range(2):
                ref = raw["hits"][:, part]/(est.N_REF//2)
                loss = raw["var"]+(raw["avg"]-ref[:, None, None])**2
                loss -= (ref*(1-ref)/(est.N_REF//2-1))[:, None, None]
                vals = mix(cost[:1], mean(w[:1], loss), budget)[0][0]
                print("Half", part, budget, "G/S G/L", vals[0]/vals[2], vals[0]/vals[4])
    if name == "all":
        for k, label in enumerate(est.METHODS):
            print("Grid", label, "ops", *map(round, cost[0, k]), "MSE_pm2", *np.round(1e12*mse[0, k], 3))
        print("Warm mean ms randomized design and methods", *np.round(1e3*raw["times"].mean(0), 4))


def header():
    print("gate-warning f69df4cd328a78c0 | base checkout 6c8d7d815fe6d8653c1ac9af4176f1e74f92c723")
    print("Data SHA256", hashlib.sha256((DATA/"models.npz").read_bytes()).hexdigest(), "freeze digest", digest())
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__, "Torch", torch.__version__)
    print("M16,10 CPU float64 first argmax. Fixed base order", *NAMES, "sigma", *SIGMAS)
    print("az.model.noisy seed", NOISE, "+b paired", COPIES, "directions. i=b*48+j PCG64 [", SAMPLE,
          ",i] iid Gaussian N", N, "shared across sigmas including unperturbed. No exclusions.")
    print("Paired bootstrap within b over i, pointwise percentile 95% intervals,", B, "draws PCG64", BOOT,
          "conditional on six bases. Call=positive point slack. No multiple-test correction.")
    print("p,q,r rank 1,2,3. Eligible q<p and p>=2. h largest before p except q. d=.75 min(M-S,S-T). "
          "No center logits, challenger, tie or endpoint observations in predictor. From center path z, "
          "slope v along x_q, q-h hidden gradient g, U=(d|v|-|z|)_+/2, C=Ug. Jhat=sum C. "
          "A if both extrapolated q-h gains positive, W if also above folded absolute q-h contrast. "
          "Each gain is the center tangent plus 2C for every kink on that side.")
    print("O=eligible error to k<p. E=O and full argmax q after both q±d edits. pairO=O and strict q>k "
          "on both endpoints of strict center loss. tie prefix requires q wins at competing-gap D=0. "
          "tiePair repeats parent selection. Single=one changed center/endpoint mask site equal to nearest "
          "central root. Exact J=q-k midpoint defect. A site's local U is propagated by downstream ReLU "
          "secants between center and endpoint mean preactivations. Oracle uses the maximum positive term.")
    print("Counts | base raw wrong", *TARGETS, "tiePair. Rates | error eligible/raw O/wrong E_perMillion E/O E/wrong tieE/E tiePair/tieO")
    print("Detect | base method", *TARGETS, "selected/raw selected/eligible E-precision E-recall FPRraw FPRelig "
          "wrong-precision O-recall tieE-recall preE-recall. All except A matched to W count within block.")
    print("Policy | base flag fixes breaks then per million fixes breaks net net-vs-sham; residual error, "
          "fractions of O and E uncorrected, fixes/flag, post-edit q wins/flag")
    print("Bend | base group count h=k single signRows(|J|>1e-8) signAcc R²_vs_zero MAE J Jhat "
          "nearest_exact(abs<1e-8) positive_pick marginUp R²_predicted_site_shift_vs_zero")
    print("Site | base group count oraclePositive peakPre peakAt peakPost predPre predAt predPost "
          "exactTimeUnit time unit near local scaled selectedCrosses exact-minus-near")
    print("Arm | base group count before then full hit rates", *ARMS, "Pair same except no before. "
          "Contrast=G minus each other arm. Pre is t<p, atP t=p. eqNear/eqLocal same raw dose as G. "
          "Lever highest other same-time center gradient, sham mean of 15 same-time other units, scaled "
          "uses sd(Wo column). E, O, tie groups are conditioning for evaluation only. Oracle and pair "
          "meaningful only on O subsets. Hidden edits may be off-manifold and use the label from rank.")
    print("Top | base t,unit=E peak/E pick/E exact/W pick/WE exact, highest 5 oracle counts")
    print("Estimator targets raw E without tie, conditional q<p p>=2 mass", est.MASS, "352 families. "
          "Average single-design risk over", est.REPS, "shuffled exact-law layouts PCG64 [", est.LAYOUT,
          ",i]. Gaussian truth PCG64 [", est.TRUTH, ",i,s] s=0/1, N", est.N_REF,
          "subtract p_hat(1-p_hat)/(N-1) from each MSE. No advice, cached grid setup charged.")
    print("Gate projects one positive switch from conditional median. Near projects first switch. "
          "Secant uses T,conditional median,M. Clip q-win intervals by inverse edits and integrate "
          "centers won by earlier k!=q. Latin=direct randomized families. Lattice=canonical direct "
          "az.estimators.lattice on eligible families. Both stop on correct or late center, failed left.")
    print("Ops est. SETUP", est.SETUP, "context randomized/canonical/iid", est.RANDOM_LINE, est.GRID_LINE,
          est.IID_LINE, "forward 2880. Charge center, full derivative and detector, suffix, intersections; "
          "secant and direct reuse prefix. Mean cost interpolation of adjacent risks only, no free averaging.")
    print("MSE | base budget iid MSE*1e12 then mixed level indices for", *est.METHODS,
          "then MSE/iid in same order and zero. Bias_pm in parts per million. Ratio G divided by "
          "secant lattice near latin zero. Grid order", est.KNOTS, est.DIRECT, est.GRIDS)


def main():
    header()
    raw = []
    for name in NAMES:
        with np.load(HERE/(name+".npz")) as z:
            assert str(z["digest"]) == digest()
            print("Cost", name, "CPU_s wall_s peak_KiB", *z["total"], "cold_grid_s", z["cold"],
                  "CPU_s panels predictions references", *z["cpu"].sum(0))
            raw.append({k: z[k] for k in ("raw", "select", "outcome", "sites", "avg", "var", "work",
                                            "times", "hits", "iid_work", "iid_n")})
    print("Run totals CPU_s wall_s peak_KiB", *total())
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), (B, len(NAMES)))
    weights = np.concatenate((np.ones_like(bs[:1]), bs)).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        for s, sigma in enumerate(SIGMAS):
            print("\nSigma", sigma)
            for b, name in enumerate((*NAMES, "all")):
                sl = slice(None) if name == "all" else slice(b, b+1)
                w = weights[:, sl].reshape(B+1, -1)
                def panel(fields, j):
                    return {k: np.concatenate([base[k][:, j] for base in raw[sl]]) for k in fields}
                mechanism(name, panel(("raw", "select", "outcome", "sites"), s), w)
                if s:
                    estimation(name, panel(("avg", "var", "work", "times", "hits", "iid_work", "iid_n"), s-1), w)
    print("Report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


def total():
    vals = []
    for name in NAMES:
        with np.load(HERE/(name+".npz")) as z:
            vals.append(z["total"])
    return *np.sum(vals, 0)[:2], np.max(vals, 0)[2]


if __name__ == "__main__":
    main()
