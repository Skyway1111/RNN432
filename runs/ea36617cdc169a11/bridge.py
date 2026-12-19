"""Post-hoc diagnosis of unmatched W0 prefix lengths in the P6 late swap contrast."""
import numpy as np

from az import overlap as o
from pulse import swapped, END, initial, early
from predict import forecast
from records import load
from scores import fmt, fscore


def inspect():
    q = load("pulsep")
    y = load("pulse")
    root = initial(q["seed"])
    late = early(root, 0, 8192)
    stock, _, ok = forecast(late, 8192, END)
    # Verify identical projected predictions for the three late interventions.
    check, _, _ = forecast(swapped(late).reshape(-1,3,10), 8192, END)
    np.testing.assert_allclose(check, q["swaps"][:,3:].reshape(-1, len(END), 10), atol=1.e-11)
    enroll = np.array([o.eligible(t[0]) for t in y["ref"][:,1]])
    j = list(END).index(24576)
    effects = fscore(y["swaps"][:,3:,j])-fscore(y["w"][:,0,j,None])
    swap = fscore(q["swaps"][:,3:,j])
    orig = swap-fscore(q["forecast"][:,0,j,None])
    fix = swap-fscore(stock[:,j,None])
    print("Exploratory P6 late bridge check, 8192+16384, eligible",enroll.sum())
    print("W0 projection fallback counts among eligible at 4096 and 8192",
          ((~q["baseok"])&enroll).sum(), ((~ok)&enroll).sum())
    print("V, M, R. Observed mean absolute treatment effects",fmt(abs(effects[enroll]).mean(0)))
    for tag,p in [("locked unmatched",orig),("post-hoc matched",fix)]:
        e = (effects-p)**2
        err = e[enroll].sum(0)
        s = (effects[enroll]**2).sum(0)
        print(tag,"MSE/zero",fmt(err/s),"MAE",fmt(abs(effects-p)[enroll].mean(0)),
              "fraction SSE from fallbacks at 4096",fmt(e[enroll&~q["baseok"]].sum(0)/err))
        ix = np.argsort(-e[enroll,0])[:4]
        print("largest V errors, seed, actual, forecast, held 4096 W, held 8192 W")
        for i in np.flatnonzero(enroll)[ix]:
            print(y["seed"][i],fmt([effects[i,0],p[i,0]]),not q["baseok"][i],not ok[i])


if __name__ == "__main__":
    inspect()
