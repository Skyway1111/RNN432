"""Development trial allocation and conditional variance under a common tilt."""
import numpy as np
from scipy.special import ndtri
from az import field
from az.estimators import refine
from experiments import conditional_integral as ci
from design import PC, PREFIX, lines, schedule
from pilot import P4, P6, P7
from rules import inputs, points, trials
from stats import rng, truth


def compare(kinds):
    ref = truth(3, np.arange(32)).mean(-1)
    unit = np.mean(ref*(1-ref), axis=0)/3000.
    for c, counts in enumerate((P4, P6, P7)):
        results = []
        for b in range(32):
            for rep in range(8):
                rates = schedule(4, PREFIX + (PC-PREFIX)*counts/8, .94)
                a, idx, q, wt, role, imp = lines(rates, rng(5190014,b,rep,c),1.25)
                x = ndtri(a*ci.TOP)
                coef = wt*imp/240
                z = np.empty((2, len(kinds)+1))
                p = []
                for w in inputs()[b]:
                    p.append(refine.sweep(field.unpack(w,16,10), x, idx, 5.5)[:, :3].sum(1))
                z[:, 0] = 1 - (1-np.array(p)) @ coef
                for j,(curve, latin) in enumerate(kinds):
                    spec,t = trials(x, idx, q, rng(5190015,b,rep,c), counts[idx[:, 2]-2], curve, latin)
                    for s,w in enumerate(inputs()[b]):
                        hit = points(w,x,spec,t)[:, 0]
                        z[s,j+1] = 1 - (1-hit) @ coef
                results.append(np.stack([(z[:, 1:]-z[:, 0:1])**2, (z[:, 1:]-ref[b, :, None])**2]))
        avg = np.mean(results, axis=0) / unit[None, :, None]
        print("counts", counts, "rows", len(x), "conditional excess .002 .004 and total .002 .004")
        for key, vals in zip(kinds, avg.reshape(4,-1).T):
            print(key, vals.round(6),flush=True)


if __name__ == "__main__":
    compare([(0., False), (.5,True), (0., "edge"),(.35, "edge"),(.65, "edge")])
