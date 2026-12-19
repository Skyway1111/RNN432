"""Route certificate from the first two possible changes of slope. No endpoint or class evaluation."""
from fractions import Fraction
import resource
import sys
import time

import numpy as np

from forecast import nominate, ranks
from measure import endpoints
from necessity import perturb
from report import B, mean, show
from trial import BOOT, COPIES, HERE, NAMES, SIGMAS, inputs, weights

ROOT = 8624208
GROUPS = ("eligible", "O", "E", "W", "WE", "one", "oneO", "oneE", "oneW", "oneWE",
          "oneTurn", "V", "Vpre", "VE", "coincident")
FIELDS = ("n", "O", "E", "single", "pre", "k=h", "W", "V", "bestIsFirst", "right", "fix",
          "break", "qFinal", "sham", "lever")


def certify(w, x, p, q, r):
    h, d, z, v, state, slope, contrast, g, u, c, best, on = nominate(w, x, p, q, r)
    n = np.arange(len(q))
    roots = np.divide(-z, v, out=np.full_like(v, np.inf), where=v != 0).reshape(-1, 160)
    first = abs(roots).argmin(1)
    radius = abs(roots[n, first])
    side = np.sign(roots[n, first])
    assert np.all((radius > 0) & np.isfinite(radius))
    layer, unit = divmod(first, 16)
    opp = np.min(np.where(roots*side[:, None] < 0, abs(roots), np.inf), 1)
    # At the first root the outgoing derivative jumps by |v_j| in the outward direction.
    # Propagate that jump through the central downstream masks until the next root.
    vel = side[:, None, None]*v
    knot = z+radius[:, None, None]*vel
    jump = np.zeros_like(state)
    for t in range(10):
        if t:
            jump = jump @ w.Wh.T
            vel[:, t] += jump
            jump *= z[:, t] > 0
        at = layer == t
        jump[at, unit[at]] = abs(v[at, t, unit[at]])
    distance = np.divide(-knot, vel, out=np.full_like(knot, np.inf), where=knot*vel < 0)
    distance[n, layer, unit] = np.inf
    # At q=0 all initial Wi*x_q gates share the zero input root, up to roundoff.
    coincident = (abs(roots) <= (1+32*np.finfo(float).eps)*radius[:, None]).sum(1) > 1
    second = np.where(coincident, radius, np.minimum(opp, radius+distance.min((1, 2))))
    one = (radius < d) & (d < second)
    pick = lambda a: a[n, layer, unit]
    directional = d*np.einsum("ij,ij->i", slope, contrast)
    gap = abs(np.einsum("ij,ij->i", state, contrast))
    all_plus = directional+2*(c*(z*v < 0)).sum((1, 2))
    wflag = on & (np.minimum(all_plus, 2*c.sum((1, 2))-all_plus) > gap)
    turn = np.minimum(-directional+2*pick(c)*(side < 0), directional+2*pick(c)*(side > 0))
    exact = one & (turn > gap)
    layer_g = g[n, layer].copy()
    layer_g[n, unit] = -np.inf
    lever = (layer_g.argmax(1)-unit) % 16
    return dict(one=one, coincident=coincident & (radius < d), first=first, wflag=wflag, exact=exact, d=d, h=h, z=z, state=state,
                dose=pick(u), j=pick(c), turn=turn, same=on & (best == first), lever=lever,
                boundary=np.minimum(abs(radius-d), abs(second-d)))


def score(w, x, p, q, r, f):
    n = np.arange(len(q))
    one, first, alert, exact = [f[key] for key in ("one", "first", "wflag", "exact")]
    layer, unit = divmod(first, 16)
    k0 = f["state"] @ w.Wo.T
    k = k0.argmax(1)
    old = (k != q) & (k < p)
    points = endpoints(x, q, f["d"])[[0, 2]]
    h = np.zeros((2, len(q), 16))
    count = np.zeros(len(q), int)
    hit = np.zeros(len(q), bool)
    for t in range(10):
        u = h @ w.Wh.T + points[:, :, t, None]*w.Wi
        changed = ((u > 0) != (f["z"][:, t] > 0)).any(0)
        count += changed.sum(1)
        hit |= (layer == t) & changed[n, unit]
        h = np.maximum(u, 0)
    end = h @ w.Wo.T
    np.testing.assert_array_equal(one, (count == 1) & hit)
    e = old & (end.argmax(2) == q).all(0)
    ix = n[one]
    patch = np.zeros((len(ix), 16))
    for t in range(10):
        patch = np.maximum(patch @ w.Wh.T + x[ix, t, None]*w.Wi, 0)
        take = layer[ix] == t
        patch[take, unit[ix[take]]] += f["dose"][ix[take]]
    y = patch @ w.Wo.T
    avg = end[:, ix].mean(0)
    err = np.max(abs(y-avg), initial=0.)
    np.testing.assert_allclose(y, avg, rtol=1e-10, atol=1e-9)
    gap = (avg-k0[ix])
    np.testing.assert_allclose(gap[np.arange(len(ix)), q[ix]]-gap[np.arange(len(ix)), f["h"][ix]],
                               f["j"][ix], atol=1e-9)
    correct = k == q
    after = correct.copy()
    after[ix] = y.argmax(1) == q[ix]
    assert after[one & e].all()
    # Controls only where the center-only one-switch warning V fires.
    sham, lever = np.zeros((2, len(q)))
    if exact.any():
        a = n[exact]
        edited = perturb(w, x[a], first[a], f["dose"][a], q[a], k[a], True)[0]
        np.testing.assert_array_equal(edited[:, 0], after[a])
        sham[a] = edited[:, 1:].mean(1)
        lever[a] = edited[np.arange(len(a)), f["lever"][a]]
    early = layer < p
    groups = np.stack([np.ones_like(e), old, e, alert, alert & e, one, one & old, one & e,
                       one & alert, one & alert & e, one & (f["turn"] > 0), exact, exact & early, exact & e, f["coincident"]])
    fields = np.stack([np.ones(len(q)), old, e, one, early & one, k == f["h"], alert, exact,
                       f["same"], correct, after & ~correct, correct & ~after, after, sham, lever])
    return groups.astype(float) @ fields.T, err, e


def panel(w, x):
    p, q, r = ranks(x)
    rows = np.flatnonzero((q < p) & (p >= 2))
    stats = np.zeros((len(GROUPS), len(FIELDS)))
    examples = np.full(3, -1, int)
    maxerr, closest = 0., np.inf
    for start in range(0, len(rows), 4096):
        ix = rows[start:start+4096]
        args = [a[ix] for a in (x, p, q, r)]
        f = certify(w, *args)
        z, err, e = score(w, *args, f)
        stats += z
        maxerr = max(maxerr, err)
        closest = min(closest, f["boundary"].min())
        for j, mask in enumerate((f["exact"], f["one"] & e, f["exact"] & e)):
            if examples[j] < 0 and mask.any():
                examples[j] = ix[mask.argmax()]
    return dict(stats=stats, maxerr=maxerr, closest=closest, examples=examples)


def rational(w, x):
    """Verify zero or one-switch winners and the hidden edit exactly on stored cases."""
    rat = np.vectorize(Fraction, otypes=[object])
    wi, wh, wo = map(rat, w)
    p, q, r = [int(a[0]) for a in ranks(x[None])]
    x = rat(x)
    d = Fraction(3, 4)*min(x[p]-x[q], x[q]-x[r])
    h = v = np.zeros(16, dtype=object)
    roots = []
    for t, u in enumerate(x):
        z = wh @ h + wi*u
        v = wh @ v + wi*int(t == q)
        roots.extend((abs(a/b), t, j, -a/b, a, b) for j, (a, b) in enumerate(zip(z, v)) if b)
        h, v = np.maximum(z, 0), v*(z > 0)
    radius, layer, unit, knot, a, b = min(roots)
    assert radius < d
    dose = (abs(b)*d-abs(a))/2
    points = np.stack([x]*4)
    points[:, q] += [-d, Fraction(0), d, knot]
    states = np.zeros((4, 16), dtype=object)
    for t in range(10):
        z = states @ wh.T + points[:, t, None]*wi
        for j, col in enumerate(z.T):
            if (t, j) == (layer, unit):
                assert col[3] == 0 and col[0]*col[2] < 0
            else:
                assert np.all(col > 0) or np.all(col < 0)
        states = np.maximum(z, 0)
        if t == layer:
            h = states[1].copy()
            h[unit] += dose
        elif t > layer:
            h = np.maximum(wh @ h+wi*x[t], 0)
    y = states @ wo.T
    assert np.all(wo @ h == (y[0]+y[2])/2)
    winners = y[:3].argmax(1)
    is_e = winners[0] == q and winners[2] == q and winners[1] != q and winners[1] < p
    if is_e:
        assert (wo @ h).argmax() == q
    return is_e


def run(b):
    start = time.perf_counter()
    raw, recount = [], np.zeros(3, int)
    for j, models in enumerate(weights(b)):
        x = inputs(b*COPIES+j, ROOT)
        batch = []
        for s, w in enumerate(models):
            data = panel(w, x)
            if j < 3:
                for m, row in enumerate(data["examples"]):
                    if row >= 0:
                        event = rational(w, x[row])
                        assert m == 0 or event
                        recount[m] += 1
            batch.append(data)
        raw.append(batch)
    saved = {k: np.array([[a[k] for a in row] for row in raw]) for k in raw[0][0]}
    total = [time.process_time(), time.perf_counter()-start, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("cert_"+NAMES[b]+".npz"), **saved, recount=recount, total=total)
    print("Certificate", NAMES[b], "CPU_s wall_s peak_KiB", *total, flush=True)


def report():
    print("Exploratory exact case on new Gaussian inputs [", ROOT, ",i], unchanged weights. From center "
          "nearest root r=min |z/v|. Along its side the derivative jump at this unit is |v|. Propagate "
          "only that derivative jump through central masks to find the next possible root. Compare to "
          "the nearest opposite-side root. Count coincident roots (relative tolerance 32 times machine epsilon) as multiple. "
          "If r<d<second, exactly one switch. For it the post-ReLU "
          "injection U at center produces the mean of both endpoint states, and by induction the mean "
          "logits. Thus always recovers E. Verified in float64 on all eligible rows. V requires one "
          "switch and the two single-site q-h lifts above folded q-h. No central winner or observed "
          "endpoint used in the certificate or V.")
    print("Rational counts by type first V, first one E, first VE per model in first 3 blocks if present "
          "(types can overlap). Exact signs at both endpoints, root and center and all ten edited logits "
          "equal to endpoint mean. Rational d from binary x; float64 d for full panel.")
    print("Cert | sigma base eligible one E oneE V VE. one/eligible, oneE/E, V-precision, V-recall, "
          "oneE peak before p, V fixes and breaks and net per million raw, V post-hit/15 sham/lever, "
          "VE all-class restoration and sham.")
    data = []
    for name in NAMES:
        with np.load(HERE/("cert_"+name+".npz")) as z:
            print("Certificate", name, "CPU_s wall_s peak_KiB", *z["total"], "rational", *z["recount"],
                  "max logit error", z["maxerr"].max(), "min distance to branch boundary", z["closest"].min())
            data.append(z["stats"])
    data = np.stack(data)
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), (B, len(NAMES)))
    bs = np.concatenate((np.ones_like(bs[:1]), bs)).astype(float)
    for s, sigma in enumerate(SIGMAS):
        for b, name in enumerate((*NAMES, "all")):
            sl = slice(None) if name == "all" else slice(b, b+1)
            wt = bs[:, sl].reshape(B+1, -1)
            arr = mean(wt, data[sl, :, s].reshape(-1, len(GROUPS), len(FIELDS)))
            g = {k: dict(zip(FIELDS, a.T)) for k, a in zip(GROUPS, arr.transpose(1, 0, 2))}
            eligible, one, e, oe, v, ve = [g[k] for k in ("eligible", "one", "E", "oneE", "V", "VE")]
            per = 1e6/(wt.shape[1]*65536)
            print("Cert", sigma, name, *(int(z["n"][0]) for z in (eligible, one, e, oe, v, ve)),
                  show(one["n"]/eligible["n"], oe["n"]/e["n"], ve["n"]/v["n"], ve["n"]/e["n"],
                       oe["pre"]/oe["n"], v["fix"]*per, v["break"]*per, (v["fix"]-v["break"])*per,
                       *(v[k]/v["n"] for k in ("qFinal", "sham", "lever")),
                       ve["qFinal"]/ve["n"], ve["sham"]/ve["n"]))
            if name == "all":
                print("Cert raw | group", *FIELDS, "(sham and lever on V subsets only; edits on one only)")
                for k, a in g.items():
                    print("Cert raw", k, *(round(x[0], 3) for x in a.values()))
    print("Certificate report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        report()
    elif sys.argv[1] == "--check":
        from az.model import load, noisy
        w = noisy(load("example"), .002, 1, 8177948)[0]
        x = inputs(0, 318221)
        assert rational(w, x[3104])
        case = inputs(48, ROOT)[[1697]]
        s0 = load("s0")
        g = certify(s0, case, *ranks(case))
        assert g["coincident"][0] and not g["one"][0]
        assert ranks(case)[1][0] == 0 and abs(case[0, 0]) < g["d"][0] and np.all(s0.Wi != 0)
        score(s0, case, *ranks(case), g)
        print("FAILED before correction: 09a6415 s0 clean [8624208,48] row 1697 eligible index 843. "
              "Predicted single but 17 masks changed, including all 16 first gates at x0=0. "
              "Now PASS retaining simultaneous roots as multiple, restarted all certificate blocks.")
        a = panel(w, x)
        assert a["maxerr"] < 1e-9
        print("PASS development witness, route count and mean logit checks. CPU_s peak_KiB",
              time.process_time(), resource.getrusage(0).ru_maxrss)
    else:
        run(int(sys.argv[1]))
