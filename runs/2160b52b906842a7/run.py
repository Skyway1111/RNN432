"""Execute from repository root with the protocol's CPU environment."""
import os
import platform
import resource
import sys
import time

import numpy as np
import scipy
from scipy.special import logsumexp

from bound import exact
from cases import (CUTS, TEST, CAL, NATURAL, REPEAT, base, ci, estimate, hashes,
                   models, ordinary, quartets, vector)
from edits import Eval, branches, counts, rankings

start = time.monotonic()


def cost(label):
    r = resource.getrusage(resource.RUSAGE_SELF)
    print("COST", label, f"cpu={r.ru_utime+r.ru_stime:.3f}s wall_since_imports={time.monotonic()-start:.3f}s",
          f"peak={r.ru_maxrss}KiB", flush=True)


def natural(label, m, c, e, iid):
    x, y, h, l = iid
    logits = m.forward(x) @ m.wo.T
    ok = logits.argmax(1) == y
    ce = logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]
    pred = c.mass * branches(e.acc)
    compare = np.stack([ok & h, ok & l], 1)
    z = []
    for p, q in zip(pred.T, compare.T):
        a, b = estimate(p)
        d, f = estimate(q)
        z.append((a - d) / np.hypot(b, f))
    print(label, "iid acc", ci(ok), "CE", ci(ce), "natural H,L", vector((ok[h].mean(), ok[l].mean())),
          "quartet vs iid z H,L correct mass", vector(z))


def final(mode):
    primary = mode == "primary"
    smoke = mode == "smoke"
    all_s, all_g = [], []
    for n, k in CUTS:
        seed = base(n, k)
        size = TEST if primary else 2048 if smoke else REPEAT
        testseed = 470999 if smoke else seed + (10000 if primary else 20000)
        calseed = 470999 if smoke else seed
        print(f"\n{mode} final 2^30 zoo + 16x10 example n={n} k={k} seed={testseed} N={size}",
              f"cal seed={calseed} N={512 if smoke else CAL}", flush=True)
        c = quartets(n, k, size, testseed)
        cal = quartets(n, k, 512 if smoke else CAL, calseed)
        print("D estimate", ci(c.w), "ESS", round(c.w.sum()**2/(c.w @ c.w)))
        iid = ordinary(n, k, 2048 if smoke else NATURAL, 470999 if smoke else seed+30000) if primary or smoke else None
        ss, gg = [], []
        for label, m in models(n):
            e, a = Eval(m, c), Eval(m, cal)
            scores = a.scores()
            print(f"\n{n}.{k}.{label}")
            if iid:
                natural(label, m, c, e, iid)
            e.overview(label)
            s = e.single(label, scores, verbose=primary)
            g = e.groups(label, a, scores, s, verbose=primary)
            ss.append(s)
            gg.append(g)
        rankings(ss, c, seed+40000, boots=32 if smoke else 512)
        counts(ss, gg)
        if k == n - 1:
            all_s.extend(ss)
            all_g.extend(gg)
        cost(f"{mode} n{n}k{k}")
    print("\nAll final last-split counts", mode)
    counts(all_s, all_g)


def early():
    for n, k in CUTS[:2]:
        seed = base(n, k)
        c = quartets(n, k, TEST, seed+10000)
        cal = quartets(n, k, CAL, seed)
        for step in ([24] if n == 3 else [24,26,27]):
            print(f"\nEarly n={n} k={k} 2^{step} seed={seed+10000} N={TEST} cal={seed} N={CAL}")
            g = []
            for name,m in models(n, step):
                if step != 24 and name != "s2":
                    continue
                e, a = Eval(m, c), Eval(m, cal)
                scores = a.scores()
                e.overview(name)
                s = e.single(name, scores, False)
                g.append(e.groups(name, a, scores, s, verbose=False))
            counts([], g)
            cost(f"early n{n} {step}")


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["OMP_NUM_THREADS"] == "2" and os.environ["OPENBLAS_NUM_THREADS"] == "1"
    print("CPU float64", platform.python_version(), np.__version__, scipy.__version__,
          "OMP=2 OPENBLAS=1 CUDA hidden. PCG64, all samples retained.")
    print("Intervals paired prefix ratio Wald 95% or paired bootstrap percentile 95% for rankings.")
    print("J=all four full-argmax correct, M=mean full accuracy. Loss baseline minus edited.")
    print("P/pure removes order x branch interaction, O/order erases order within branch.")
    print("sham=+/- order-only. ab=exchange a,b in order edit. eq=smaller H/L centered norm.")
    print("dir,ab,eq,eq-ab,pair are target-minus-other branch losses. ab subtracts swap-sham except in H,L lines.")
    for mode in sys.argv[1:] or ("checks", "primary", "repeat", "early"):
        if mode == "checks":
            from checks import check
            hashes()
            exact()
            check()
        elif mode == "early":
            early()
        elif mode in ("smoke", "primary", "repeat"):
            final(mode)
        else:
            raise ValueError(mode)
        cost(mode)
