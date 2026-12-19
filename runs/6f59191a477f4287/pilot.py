"""Development diagnostics on the first 32 starts only. No forecasts for the audit split."""
import sys
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from az import field
from az.estimators import refine
from experiments import conditional_integral as ci
from design import GC, PC, PREFIX, family, lines, schedule
from rules import FAMILY, LINE, NODE, SETUP, inputs, points, trials
from stats import loss, rng, truth

P4 = np.array([4,4,4,4,4,5,6,8])
P5 = np.array([4,4,4,4,5,5,6,7])
P6 = np.array([4,4,5,5,5,6,7,9])
P7 = np.array([5,5,5,6,6,7,8,10])


def cell(b, rep, n):
    pair = inputs()[b]
    cap = 2160000*n
    tests = {}

    def add(name, out, setup, coef=1., imp=1.):
        out = np.array(out)
        wx = np.broadcast_to(coef, out.shape[1:2])
        mis = (1-out[:, :, 0])*imp
        cost = np.cumsum(out[:, :, 1], axis=1)+setup
        done = cost <= cap
        est = 1-np.sum(done*mis*wx, axis=1) / (done @ wx)
        tests[name] = np.stack([est, 1-mis@wx/wx.sum(), cost[:, -1]/cap, done.mean(1)], axis=-1)

    for label, mode, power in [("plain","plain",1.), ("pair","pair",1.), ("min","min",1.),
                               ("tilt","min",1.3), ("near","near",1.), ("nearTilt","near",1.3)]:
        x, spec, trial, wt = family(n, rng(5190010,b,rep,n), mode, power)
        add(label, [points(w, x, spec, trial) for w in pair], SETUP+FAMILY*len(x), imp=wt)

    for c, counts in enumerate([P4,P5,P6,P7]):
        rates = schedule(n, PREFIX + (PC-PREFIX)*counts/8, .94)
        unit, idx, q, weight, role, imp = lines(rates, rng(5190011,b,rep,n,c))
        x = ndtri(ci.TOP*unit)
        for j, (curve, latin) in enumerate([(0.,False), (.5,True)]):
            spec, trial = trials(x, idx, q, rng(5190012,b,rep,n,c), counts[idx[:, 2]-2], curve, latin)
            add(f"P{c+4}:{j}", [points(w, x, spec, trial) for w in pair],
                SETUP+LINE*len(x)+NODE*len(trial), weight)
    for label, power, reverse in [("base",1.,False), ("focus",1.25,False), ("reverse",1.,True)]:
        # One geometry for the exact rule and the E8 split.
        unit, idx, q, weight, role, imp = lines(schedule(n, GC), rng(5190013,b,rep,n), power, reverse)
        x = ndtri(ci.TOP*unit)
        results = []
        for w in pair:
            out = refine.sweep(field.unpack(w,16,10), x, idx, 5.5)
            results.append(np.column_stack([out[:, :3].sum(1), out[:, 3]]))
        add(label, results, SETUP+LINE*len(x), weight, imp)
    return tests


def report(nb, reps, n):
    t = perf_counter()
    rows = [cell(b, rep, n) for b in range(nb) for rep in range(reps)]
    data = np.array([list(row.values()) for row in rows]).reshape(nb, reps, -1, 2, 4)
    ref = truth(3, np.arange(nb))
    v = ref.mean(-1)
    expected = (v*(1-v)*2**22/(2**22-1)).mean(0)/(750*n)
    errors = (data[..., :2] - v[:,None,None,:,None])**2
    ratios = errors.mean((0,1))/expected[:,None] - 750*n/2**22
    work = data[..., 2:].mean((0,1,3))
    print("Starts 0..",nb-1,"reps", reps,"n",n,"pilot CPU path wall s",perf_counter()-t)
    print("Rule .002 .004 capped then full, mean price/cap, completion")
    for name, r, p in zip(rows[0], ratios, work):
        print(name, *np.r_[r.T.ravel(), p].round(5), flush=True)


if __name__ == "__main__":
    for n in map(int,sys.argv[3:]):
        report(int(sys.argv[1]), int(sys.argv[2]), n)
