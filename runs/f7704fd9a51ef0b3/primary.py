"""Start-level contrasts. A positive signed margin means a prediction cleared its bound."""
import numpy as np
from paths import BASE


def primary(m):
    one = np.ones(len(m["same-U"]))
    p = []

    def greater(name, x, threshold=0.):
        p.append((name, x, one, threshold, 1))

    def less(name, x, y, threshold):
        p.append((name, x, y, threshold, -1))

    greater("P1 4096 choice", m["same-U"][:, 2], .61)
    greater("P1 4096 mistake", m["wrong-U"][:, 2], .50)
    greater("P1 4096 increment signs", m["sign-Ur"][:, 2, 1], .68)
    u = m["sse-U"]
    z = m["sse-zero"]
    less("P1 4096 W/freeze", u[:, 2, 0], z[:, 2, 0], .4)
    less("P2 late W/freeze", u[:, -1, 0], z[:, -1, 0], .7)
    less("P2 late W/init", u[:, -1, 0], m["sse-init"][:, -1, 0], .9)
    less("P2 late inc/zero", u[:, -1, 1], z[:, -1, 1], .95)
    for k in "QC":
        less(f"P3 late W/{k}", u[:, -1, 0], m[f"sse-{k}"][:, -1, 0], 1.)
    gain = m["brier-prior"] - m["brier-U"]
    greater("P4 4096 prior minus U", gain[:, 2])
    greater("P4 4096 Q minus U", (m["brier-Q"]-m["brier-U"])[:, 2])
    greater("P4 .25 early−late gain", .25*gain[:, 2]-gain[:, -1])
    greater("P5 late detector", m["role-U"][:, -1], .42)
    greater("P5 detector over max a", (m["role-U"]-m["role-input"])[:, -1], .10)
    return p


def bootstrap(n):
    rng = np.random.default_rng(BASE + 9000)
    return rng.multinomial(n, np.full(n, 1/n), 20000).astype(float)


def inference(m, draws):
    p = primary(m)
    num = np.column_stack([a[1] for a in p])
    den = np.column_stack([a[2] for a in p])
    est = num.sum(0)/den.sum(0)
    boot = (draws @ num)/(draws @ den)
    sd = boot.std(0, ddof=1)
    q = np.quantile(np.max(abs(boot-est)/np.maximum(sd, 1e-15), axis=1), .95)
    print("Primary. Pointwise percentile and simultaneous two-sided max-standardized 95% intervals.")
    print("20k paired resamples of starts, fixed designs, calibration and panels. Max critical", q)
    print("name | estimate | pointwise | simultaneous | goal | verdict")
    for j, (name, _, _, cut, sign) in enumerate(p):
        x, a = est[j], q*sd[j]
        lo, hi = np.quantile(boot[:, j], [.025, .975])
        delta = sign*(x-cut)
        verdict = "met" if delta > a else "refuted" if delta < -a else "unresolved"
        print(f"{name:25} {x: .6f} [{lo:.6f},{hi:.6f}] [{x-a:.6f},{x+a:.6f}] {'>' if sign>0 else '<'}{cut:.4f} {verdict}")
    return est
