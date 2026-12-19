"""Independent Torch checks of all first layouts and the first eight Gaussian directions per base."""
from itertools import combinations
import resource
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import beta
import torch

from az.model import correct, logits
from events import FIELDS, GROUPS
from report import show
from trial import (BOOT, BUDGETS, CHECK, COPIES, GAP, HERE, LAYOUT, METHODS, N, NAMES, NOISE, RANDOM, REPS,
                   SIGMAS, TRUTH, digest, load, noisy)


def output(w, x):
    a = torch.from_numpy(x.reshape(-1, 10))
    y = [logits([w], chunk[None])[0].numpy() for chunk in a.split(8192)]
    return np.concatenate(y).reshape(x.shape)


def positions(i):
    """Rebuild first Latin block with explicit combinations and independent inverse CDF."""
    rng = np.random.default_rng([LAYOUT, i])
    m = 2*REPS*90
    free = rng.random((m, 8))[:90].argsort(1)
    stratum = rng.random((m, 8, 9))[:90].argsort(1)
    unit = ((stratum + rng.random((90, 8, 9)))/8).reshape(720, 9)
    T = beta.ppf(unit[:, 0], 8, 3)
    x = np.empty((720, 10))
    rank = []
    for b, (a, c) in enumerate(list(combinations(range(10), 2))*2):
        other = [j for j in range(10) if j not in (a, c)]
        for z in range(8):
            h = 8*b+z
            o = other[free[b,z]]
            low = [j for j in other if j != o]
            tau = 1-T[h]
            high = tau*unit[h,1]**(0.5 if b >= 45 else 1.)
            x[h, low] = ndtri(unit[h, 2:]*T[h])
            x[h, [a,c,o]] = -ndtri([high,high,tau] if b >= 45 else [tau,tau,high])
            rank += [(c,a,o,c), (a,c,o,a)] if b >= 45 else [(o,a,c,c), (o,c,a,a)]
    return x.repeat(2, axis=0), np.array(rank).T


def direct(w, i):
    x, (p,q,r,c) = positions(i)
    n = np.arange(len(q))
    upper = p == c
    edges = [0, .04, .15, .5]
    trace = [output(w, x)]
    u, wt = np.polynomial.legendre.leggauss(4)
    y = x.copy()
    for a, b in zip(edges, edges[1:]):
        t = (a+b)/2 + (b-a)*u/2
        prob = wt*np.exp(-3*t)
        for pos, speed in [(p,2),(q,1)]:
            surv = ndtr(-x[n,pos,None])*np.exp(-speed*t)
            density = np.exp(-.5*ndtri(surv)**2)/np.sqrt(2*np.pi)
            y[n,pos] += speed*(b-a)*np.average(surv/density, axis=1, weights=prob)
        trace.append(output(w, y))
    logit = np.stack(trace)
    wins = logit.argmax(2) == q
    lock = np.where(wins.any(0), wins.argmax(0), 3)
    m = logit[:,n,q,None]-logit
    # Intersect winning intervals using endpoint signs.
    full, sec = np.zeros((2, len(q)))
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        left, right = m[k], m[k+1]
        change = ((left < 0) != (right < 0))
        root = a+(b-a)*np.divide(left, left-right, out=np.zeros_like(left), where=change)
        lo = np.where(left < 0, np.where(change, root, b), a).max(1)
        hi = np.where(right < 0, np.where(change, root, a), b).min(1)
        amount = np.maximum(0, np.exp(-3*lo)-np.exp(-3*hi))
        full += amount
        sec += np.where(k < lock, amount, 0.)
    full += np.exp(-1.5)*wins[-1]
    sec += np.exp(-3*np.asarray(edges)[lock])*wins.any(0)

    shift = (logit[1]-logit[0])[n^1]
    shift[n,q], shift[n,c] = shift[n,c].copy(), shift[n,q].copy()
    projected = logit[0]+3.75*shift
    keys = np.random.default_rng([RANDOM, i]).random(len(n))
    margin = np.where(np.arange(10) == q[:,None], -np.inf, -m[0])
    outside = np.where(np.arange(10) == c[:,None], -np.inf, margin)
    candidate = projected-projected[n,q,None]
    candidate[n,q] = -np.inf
    score = np.stack([candidate.max(1), keys, margin.max(1), outside.max(1)])
    answers = np.tile(sec, (6,1))
    answers[-1] = full
    start = np.minimum(p, q)
    costs = 410+256*(9-start)+32*(10-start)
    common = 36000+720*4240
    work = np.full(6, common + costs @ lock)
    work[1:5] += 216+np.array([96,48,48,48])*wins[0].sum()
    work[-1] = common + 3*costs.sum()
    warn = np.zeros(len(q), bool)
    for side in (0,1):
        for j in range(9):
            ids = np.flatnonzero(wins[0] & (upper == side) & (start == j))
            for t, value in enumerate(score, start=1):
                sel = sorted(ids, key=lambda row: -value[row])[:(len(ids)+4)//8]
                answers[t,sel] = full[sel]
                work[t] += 3*costs[sel].sum()
                if t == 1:
                    warn[sel] = True
    return x,p,q,r,wins[0],warn,candidate.argmax(1),answers,work


def equivalent(w):
    rng = np.random.default_rng(318220)
    order = rng.permutation(16)
    scale = np.exp2(rng.integers(-4, 5, 16))
    # Hidden units permuted and positively rescaled. Common readout shift and output scale.
    return type(w)(w.Wi[order]*scale, w.Wh[np.ix_(order, order)]*scale[:,None]/scale,
                   (2*w.Wo[:,order]+rng.standard_normal(16))/scale)


def replay(w, i, s, z, j):
    base = direct(w,i)
    x,p,q,r,won,warn,winner,answers,work = base
    if j < 2:
        transformed = direct(equivalent(w),i)
        for n in (4,5,6,8):
            np.testing.assert_array_equal(transformed[n], base[n])
        np.testing.assert_allclose(transformed[7],answers,atol=1e-9,rtol=0)
    stat = z["stats"][j]
    g = dict(zip(GROUPS, stat))
    wt = np.where(np.arange(len(q)) < 720, 2., 1.)/2160
    np.testing.assert_allclose(answers @ wt, z["n8"][j], rtol=0, atol=1e-10)
    np.testing.assert_allclose(wt @ warn, g["warn"][0], atol=1e-12)
    assert work[1]-48*won.sum() == work[2] == work[3] == work[4]
    # Original exponential law and a separate log-domain transform of both moving positions.
    edges = [0, .04, .15, .5, np.inf]
    raw = np.random.default_rng([GAP,i]).random((len(q), 2, 64))
    widths, gap = [], []
    off = 0
    for k, size in enumerate((8,16,24,16)):
        a,b = np.exp(-3*np.asarray(edges[k:k+2]))
        v = (raw[:,:,off:off+size]+np.arange(size))/size
        gap.append(-np.log((1-v)*a+v*b)/3)
        widths.extend([(a-b)/size]*size)
        off += size
    d = np.concatenate(gap, 2)
    inputs = x[:,None,None].repeat(2,1).repeat(64,2)
    n = np.arange(len(q))
    for pos, rate in ((p,2),(q,1)):
        inputs[n,:,:,pos] = -ndtri(np.exp(np.log(ndtr(-x[n,pos,None,None]))-rate*d))
    out = output(w, inputs).argmax(-1)
    prob = (out == q[:,None,None]) @ widths
    np.testing.assert_allclose(wt @ prob, z["anchor"][j], rtol=0, atol=1e-12)
    loss = (answers-prob[:,0])*(answers-prob[:,1])
    np.testing.assert_allclose(loss @ wt, [g["all"][FIELDS.index("mse"+k)] for k in METHODS],
                               rtol=0, atol=1e-11)
    selected = won[:,None,None] & (out != q[:,None,None])
    u,v,b = np.nonzero(selected)
    k = out[u,v,b]
    mass = np.asarray(widths)[b]*wt[u]/2
    old = (k < p[u]) & (q[u] < p[u])
    np.testing.assert_allclose(mass @ old, g["W0"][FIELDS.index("toOld")], atol=1e-13)
    np.testing.assert_allclose(mass @ (warn[u] & (k == winner[u])), g["warn"][FIELDS.index("hitW")], atol=1e-13)
    if old.any():
        u,v,b,k = u[old],v[old],b[old],k[old]
        xx = inputs[u,v,b]
        row = np.arange(len(u))
        lo = xx.copy()
        lo[row,p[u]] = -ndtri(np.exp(.25*np.log(ndtr(-xx[row,p[u]]))+.75*np.log(ndtr(-xx[row,q[u]]))))
        np.testing.assert_array_equal(lo.argsort(1), xx.argsort(1))
        two = np.stack((xx,lo))
        two[:,row,q[u]], two[:,row,k] = two[:,row,k].copy(), two[:,row,q[u]].copy()
        result = output(w, np.concatenate([lo[None], two]))
        margins = result[:,row,q[u]]-result[:,row,k]
        for field, a in (("oldPair",margins[0]>0), ("swapDelta",margins[1]-margins[2])):
            np.testing.assert_allclose(mass[old] @ a, g["W0"][FIELDS.index(field)], atol=1e-11)
    if j < 2*CHECK:
        rng = np.random.default_rng([TRUTH,i,s])
        counts = []
        for _ in range(N//8192):
            data = torch.from_numpy(rng.standard_normal((1,8192,10)))
            counts.append(correct([w],data).sum().item())
        np.testing.assert_array_equal(np.array(counts).reshape(2,-1).sum(1), z["hits"][j])

    # Integrate over all matched subsets. Variances add across independent work strata.
    choice = np.zeros(len(q))
    variance = 0.
    strata = np.minimum(p,q) + 9*(n >= 720)
    for g in range(18):
        rows = (strata == g) & won
        size = rows.sum()
        take = (size+4)//8
        if take:
            choice[rows] = take/size
            delta = (answers[-1,rows]-answers[0,rows])*wt[rows]
            variance += take*(1-take/size)*delta.var(ddof=1)
    conditional = wt @ (loss[0]+choice*(loss[-1]-loss[0]))
    expected = wt @ (answers[0]+choice*(answers[-1]-answers[0]))
    return conditional, expected, variance


def validate(rows):
    for item in rows:
        for key in ("avg","var","cost","hits","stats"):
            assert np.isfinite(item[key]).all()
        for ids in (("lower","upper"), ("W0","first04","first15","first50","lost50")):
            stats = dict(zip(GROUPS,item["stats"].transpose(1,0,2)))
            np.testing.assert_allclose(sum(stats[g] for g in ids),stats["all"],atol=1e-11)
        for ids in (("warn","clear"), ("demote","runner"), ("lowerWin","upperWin")):
            np.testing.assert_allclose(sum(stats[g] for g in ids), stats["W0"], atol=1e-11)
        np.testing.assert_allclose(stats["W0"][:,FIELDS.index("gateP")]+stats["W0"][:,FIELDS.index("suffix")],
                                   stats["W0"][:,FIELDS.index("interaction")],atol=1e-11)
        v = item["cost"]
        np.testing.assert_array_equal(v[:,2], v[:,3])
        np.testing.assert_array_equal(v[:,2], v[:,4])
    for s, sigma in enumerate(SIGMAS):
        avg, var, ops, hits = [np.concatenate([d[k][s::2] for d in rows]) for k in ("avg","var","cost","hits")]
        for label, count, n in (("first",hits[:,0],N//2),("second",hits[:,1],N//2),("all",hits.sum(1),N)):
            p = count/n
            loss = np.mean(var + (avg-p[:,None,None])**2, 0) - np.mean(p*(1-p))/(n-1)
            risk = np.array([np.interp(BUDGETS[1], c, l) for c,l in zip(ops.mean(0),loss)])
            print("Pooled Gaussian",sigma,label,"4.32M W/S,R,M,O,A",risk[1]/risk[[0,2,3,4,5]])


def integrate_random(raw, random):
    print("Analytic random recheck, first n8 layout. Same extra knot work in each stratum. "
          "For k of n rows weight each change by k/n. Aggregate variance adds "
          "k*(1-k/n)*sample_variance(weighted changes) per stratum. This prices one draw.")
    print("Random | sigma base conditional MSE W/analytic R, empirical R/analytic R, "
          "gain ratio (S-W)/(S-analytic R), aggregate n8 W/analytic R, empirical R/analytic R")
    draws = np.random.default_rng(BOOT).multinomial(COPIES,np.full(COPIES,1/COPIES),size=(10000,len(NAMES)))
    weights = np.concatenate([np.ones_like(draws[:1]),draws]).astype(float)
    for s,sigma in enumerate(SIGMAS):
        for b,name in enumerate((*NAMES,"all")):
            sl = slice(None) if name == "all" else slice(b,b+1)
            w = weights[:,sl].reshape(len(weights),-1)
            def read(k):
                return np.concatenate([d[k][s::2] for d in raw[sl]])
            exact,ex,vr = random[sl,s].reshape(-1,3).T
            sec,target,rnd = (w @ read("stats")[:,0,[FIELDS.index("mse"+k) for k in ("S","W","R")]]).T
            p = read("hits").sum(1)/N
            v = p*(1-p)/(N-1)
            full = w @ ((ex-p)**2+vr-v)
            wt,rt = (w @ ((read("n8")[:,1:3]-p[:,None])**2-v[:,None])).T
            expected = w @ exact
            print("Random",sigma,name,show(target/expected,rnd/expected,(sec-target)/(sec-expected),
                                          wt/full,rt/full))


def main():
    start = time.perf_counter()
    if "--check" in sys.argv:
        from trial import evaluate
        w = noisy(load("s1"),.004,1,900733)[0]
        sample = evaluate(w,989818,0,smoke=True)
        replay(w,989818,0,{k:np.array([a]) for k,a in sample.items()},0)
        values = np.array([.1,.8,-.4,.02,1.3,.05,0])
        pairs = np.array([sum(v) for v in combinations(values,2)])
        np.testing.assert_allclose(pairs.var(),2*(1-2/7)*values.var(ddof=1))
        print("PASS independent development replay and finite population variance")
    else:
        raw = []
        random = np.empty((len(NAMES),2,COPIES,3))
        for b, name in enumerate(NAMES):
            with np.load(HERE/(name+".npz")) as z:
                assert z["digest"] == digest()
                data = {k:z[k] for k in ("avg","var","cost","n8","hits","stats","anchor")}
            for s,sigma in enumerate(SIGMAS):
                for j,w in enumerate(noisy(load(name),sigma,COPIES,NOISE+b)):
                    random[b,s,j] = replay(w,b*COPIES+j,s,data,2*j+s)
            raw.append(data)
            print("Verified",name,2*COPIES,"models, CPU s",time.process_time(),flush=True)
        validate(raw)
        integrate_random(raw,random)
        print("PASS first layout, first direction/base/sigma, seed 318220: dyadic hidden rescaling, "
              "permutation, shared readout shift, doubling output. W0, warnings, challengers and work identical, "
              "all row estimates within 1e-9.")
        print("PASS all directions per base/sigma: independent positions, knots, selectors and n8 estimates, "
              "Torch gap references and corrected losses, warned challenger, old-pair response, "
              "rank invariance and swap effects. First 8 directions/base and sigma, both halves of",2*len(NAMES)*CHECK*N,"Gaussian inputs. "
              "All shards finite, disjoint partitions and matched work checked.")
    print("Verification CPU_s wall_s peak_KiB",time.process_time(),time.perf_counter()-start,
          resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    main()
