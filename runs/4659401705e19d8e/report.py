"""Paired context-block inference. Five checkpoints per age are fixed effects."""
from hashlib import sha256
import sys

import numpy as np

from probe import HERE, BLOCK, PANELS, COLUMNS, METHODS

BOOT = 20000
TESTS = [
    ("P1 init W/D", "<", .15), ("P1 final W/D", ">", .60), ("P1 rise W/D", ">", .45),
    ("P2 final Iall/W", ">", .50), ("P2 final Ipre/W", ">", .12),
    ("P3 gate-add F1", ">", .02), ("P3 gate-reverse F1", ">", 0),
]


def load(panel):
    root, n, ages = PANELS[panel]
    with np.load(HERE/f"{panel}.npz") as z:
        assert list(z["names"]) == COLUMNS and list(z["ages"]) == ages
        a, counts = z["stats"], z["counts"]
        assert a.shape == (n//BLOCK, len(ages), 5, len(COLUMNS))
        assert counts.sum() == 2*n
    print(f"\n{panel} n={n} root={root} sha256({a.shape})={sha256(a.tobytes()).hexdigest()}")
    return a, counts


def metrics(raw, n):
    # raw holds all pooled moments followed by individual error means and second moments.
    c = dict(zip(COLUMNS, np.moveaxis(raw[..., :len(COLUMNS)], -1, 0), strict=True))
    p, p2 = np.split(raw[..., len(COLUMNS):], 2, axis=-1)
    T = (p*(1-p)+(p2-p*p)/(n-1)).mean(-1)
    D, W, J = (c[x] for x in ("D", "W", "J"))
    c.update(T=T, B=D-W, O=T-D)
    for col in ("D", "W", "J", "O", "B", "frozen"):
        c[col+"/T"] = c[col]/T
    for col in ("W", "B", "J", "frozen", "aligned", "balanced", "Jall", "Jpre"):
        c[col+"/D"] = c[col]/D
    for label in ("pre", "low", "all"):
        c["I"+label+"/W"] = c["I"+label]/W
        c["order-"+label+"/D"] = (c["I"+label]+c["B"+label])/D
        c["J"+label+"/J"] = c["J"+label]/J
    for k, v in (("pre", c["Ipre"]), ("other-lows", c["Ilow"]-c["Ipre"]),
                 ("leaders", c["Iall"]-c["Ilow"]), ("sym", W-c["Iall"])):
        c["W-"+k+"/D"] = v/D
    c["residual"] = (D-J-c["frozen"])/D
    for m in METHODS:
        for label, num, den in (("F1", 2*c[m+"_tp"], c[m+"_pred"]+c["truth"]),
                                ("prec", c[m+"_tp"], c[m+"_pred"]),
                                ("rec", c[m+"_tp"], c["truth"])):
            c[m+"_"+label] = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
    return c


def pack(a):
    return np.concatenate((a.mean(-2), a[..., 0], a[..., 1]), axis=-1)


def resample(a, seed):
    m, t = a.shape[:2]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(m, np.full(m, 1/m), size=BOOT)
    weights = np.vstack((np.ones(m), counts))/m
    return metrics((weights @ pack(a).reshape(m, -1)).reshape(BOOT+1, t, -1), m*BLOCK)


def registered(c):
    w0, w1 = c["W/D"].T
    g = c["gate_F1"][:, 1]
    return np.column_stack([w0, w1, w1-w0, c["Iall/W"][:, 1], c["Ipre/W"][:, 1],
                            g-c["add_F1"][:, 1], g-c["reverse_F1"][:, 1]])


def pointwise(label, a):
    lo, hi = np.quantile(a[1:], [.025, .975])
    print(f"{label:24} {a[0]: .6f} [{lo: .6f},{hi: .6f}]")


def table(a, labels, keys):
    print("model  " + "".join(f"{s:>12}" for s in keys))
    for i, label in enumerate(labels):
        print(f"{label:7}"+"".join(f"{a[k][i]:12.6f}" for k in keys))


def endpoints(panel, seed):
    a, counts = load(panel)
    n = len(a)*BLOCK
    c = resample(a, seed)
    x = registered(c)
    se = x[1:].std(0, ddof=1)
    cutoff = np.quantile(np.max(abs(x[1:] - x[0])/se, axis=1), .95)
    print(f"Paired 95% max-|t|, {BOOT} draws root {seed}, block {BLOCK}, critical {cutoff:.4f}")
    for (name, op, threshold), mu, h in zip(TESTS, x[0], se*cutoff):
        ok = (mu+h < threshold) if op == "<" else (mu-h > threshold)
        print(f"{name:22} {op}{threshold:4.2f} {mu: .6f} [{mu-h: .6f},{mu+h: .6f}] {'pass' if ok else 'MISS'}")
    for t, label in enumerate(("init", "final")):
        print(f"\n{label} pooled, secondary pointwise 95% intervals")
        for key in ("p", "T", "D", "W", "J", "D/T", "W/T", "B/T", "O/T", "J/T", "frozen/T",
                    "W/D", "W-sym/D", "W-leaders/D", "W-other-lows/D", "W-pre/D",
                    "Ipre/W", "Ilow/W", "Iall/W", "order-pre/D", "order-low/D", "order-all/D",
                    "J/D", "Jpre/J", "Jlow/J", "Jall/J", "Jpre/D", "Jall/D",
                    "frozen/D", "aligned/D", "balanced/D", "residual"):
            pointwise(key, c[key][:, t])
        for key in ("W", "J"):
            print(f"{key} share by low, middle, high band", *[f"{c[key+b][0, t]/c[key][0, t]:.6f}" for b in ("lo", "mid", "hi")])
        s = a.mean(axis=0)[t]
        single = metrics(pack(s[:, None]), n)
        names = [f"s{i}" for i in range(5)]
        table(single, names, "p T D/T W/D J/D frozen/D Ipre/W Ilow/W Iall/W order-all/D".split())
        if t:
            table(single, names, [k+"_F1" for k in METHODS])
    print("\nFinal minus init, paired")
    for key in ("D/T", "W/T", "B/T", "J/T", "frozen/T"):
        pointwise(key, c[key][:, 1]-c[key][:, 0])
    print("\nFinal k=5..9. q-weighted. Both target orientations, X0 -> X1.")
    valid = counts[4:9].sum()/counts.sum()
    print(f"Eligible mass {valid:.6f}, true switch rate given eligible {c['truth'][0,1]/valid:.6f}")
    for m in METHODS:
        for suffix in ("F1", "prec", "rec"):
            key = m+"_"+suffix
            pointwise(key, c[key][:, 1])
        if m != "gate":
            pointwise("gate-minus-"+m, c["gate_F1"][:, 1]-c[m+"_F1"][:, 1])


def ages():
    a, _ = load("ages")
    print("Counts are log2 training sequences. All 50 intermediate checkpoints.")
    table(metrics(pack(a).mean(0), len(a)*BLOCK), [f"2^{i}" for i in range(20, 30)],
          "p T D/T W/D J/D frozen/D Ipre/W Ilow/W Iall/W order-all/D".split())
    for s in range(5):
        single = a.mean(0)[:, s:s+1]
        table(metrics(pack(single), len(a)*BLOCK), [f"s{s}.{i}" for i in range(20, 30)],
              "p D/T W/D J/D Ipre/W Iall/W".split())


if __name__ == "__main__":
    for panel in sys.argv[1:] or ("main", "replay", "ages"):
        if panel == "ages":
            ages()
        else:
            endpoints(panel, 5148000+(panel == "replay"))
