"""Reconstruct charges, scores and held examples without running the study again."""
from collections import Counter
import csv
from math import fsum, isclose
from time import process_time
import sys

import numpy as np
import torch

from az.estimators import lattice
from az.model import logits
from check import independent
from iid import BATCH, classify
from score import BOOT, REPS
from study import (CACHE, CAPS, CODES, COPIES, FULL, LEVELS, METHODS, NAMES, NREF, ROOT,
                   SIGMA, digest, estimate, model_id, observed, old, panel, read, solve)


def audit_table(p,o):
    # Scalar arithmetic on the integer hits and totals. No score helpers.
    count = o["hist"].sum((1,3))
    assert (count[:-6,0]==NREF).all()
    limits = np.random.default_rng(BOOT).multinomial(COPIES,np.full(COPIES,1/COPIES),REPS)
    maxdiff,rows,intervals = 0.,0,0
    labels = Counter()
    with (ROOT/"scores.csv").open() as f:
        for row in csv.DictReader(f):
            name = row["base"]
            g = SIGMA.index(float(row["sigma"]))
            start = g*6*COPIES
            if name == "pool":
                lo,hi = 0,6
            elif name == "other":
                lo,hi = 1,6
            else:
                lo = NAMES.index(name)
                hi = lo+1
            j = LEVELS.index(int(row["n"]))
            m = METHODS.index(row["method"])
            samples = range(start+lo*COPIES,start+hi*COPIES)
            assert len(samples)==int(row["copies"])
            err,full,used,raw = [],[],[],[]
            for t in samples:
                n,h = map(int,count[t])
                x,c = p["forecast"][t,j,m]
                v = h*(n-h)/(n*(n-1))
                d = (float(x)*n-h)**2/n**2
                raw.append(d)
                err.append(d-v/n)
                full.append(v/(int(row["cap"])//2880))
                used.append(v/(int(c)//2880))
            ratios = dict(full=fsum(err)/fsum(full),spent=fsum(err)/fsum(used),raw=fsum(raw)/fsum(full))
            if name=="example" and not g and not m:
                for k,d in (("full",full),("spent",used)):
                    q = np.quantile((limits@err)/(limits@d),[.025,.975])
                    ratios[k+"_lo"],ratios[k+"_hi"] = q
                    intervals += 1
            for key,computed in ratios.items():
                assert isclose(computed,float(row[key]),abs_tol=5e-12,rel_tol=2e-12),(row,computed)
                maxdiff = max(maxdiff,abs(computed-float(row[key])))
            rows += 1
            labels[name] += 1
    assert rows==2*8*(9*len(METHODS)-5)
    print("Recomputed rows",rows,"bootstrap intervals",intervals,"largest absolute difference",maxdiff)


def replay(quick):
    torch.set_num_threads(1)
    p,o = [read(ROOT/f"{key}.npz") for key in ("forecast","observed")]
    print("Stored arrays",digest(p),digest(o))
    np.testing.assert_equal(p["model"],o["model"])
    audit_table(p,o)
    exact,control,truth,check = 0,0,0,0
    ws = []
    z = 0
    for g in range(3):
        for b in range(6):
            for j,w in enumerate(panel(g,b)):
                row = z
                z += 1
                assert model_id(w)==p["model"][row]
                if quick and (b or j):
                    continue
                # The extended-budget prediction and charge must reproduce bit for bit.
                pred,cost,counters = solve(w,CAPS[-1])
                assert (pred,cost)==tuple(p["forecast"][row,-1,0])
                np.testing.assert_equal(counters[:-1],p["counters"][row,-1,:6])
                exact += 1
                if j:
                    continue
                for t,c in enumerate(CAPS):
                    assert estimate(w,c)==tuple(p["forecast"][row,t,0])
                    assert old.estimate(w,c)==tuple(p["forecast"][row,t,1])
                    assert lattice.estimate(w,c)==tuple(p["forecast"][row,t,2])
                    control += 1
                if g==2 or (quick and g):
                    continue
                ws.append(w)
                r = observed(w,g,b,0,NREF)
                for key in ("model","hist","draw","sparse"):
                    np.testing.assert_equal(r[key],o[key][row])
                np.testing.assert_equal(r["family_hist"],o["family_hist"][(6*g+b)*FULL])
                truth += 1
                for h in range(2):
                    x = np.random.default_rng([2141000,g,b,0,h]).standard_normal((10,BATCH))
                    a,t,k = classify(w,x)
                    np.testing.assert_equal(logits([w],torch.tensor(x.T)[None])[0].argmax(-1).numpy(),a)
                    np.testing.assert_equal(x.argsort(0)[-2],t)
                    np.testing.assert_equal(x.argsort(0)[-1:-4:-1].T@np.array([100,10,1]),k)
                    check += BATCH
            print("Replay",g,NAMES[b],"CPU",round(process_time(),3),flush=True)
    assert z==len(p["model"])
    print("Model IDs",z,"n256 forecasts",exact,"full forecasts with old and Torch QMC",control,
          "references incl iid draws",truth,"Torch labels/tags",check)
    independent(ws,n=8)
    independent(ws,n=256,take=96)
    print("Replay CPU",process_time())


if __name__=="__main__":
    replay("quick" in sys.argv)
