"""Additional fresh exploratory diagnostic: intervene only on ordinary rank-preserving inputs."""
import resource
import sys
import time

import numpy as np
from scipy.optimize import brentq
import torch

from az.model import logits
from certificate import certify
from forecast import nominate, ranks
from measure import forward
from necessity import perturb
from report import B, mean, show
from trial import BOOT, COPIES, HERE, NAMES, SIGMAS, weights

SEED, SIZE = 8624209, 131072
ARMS = ("q", "opposite", "pPlus", "pMinus", "below", "farPlus", "farMinus", "hidden", "sham", "lever")
GROUPS = ("V", "before", "at", "after", "E", "beforeE", "correct", "wrong", "k=h", "atQ", "between")
FIELDS = ("n", "wrong", "O", "E", "rival", "facing", "flipSide", "frac", "amount", "clipped",
          *("fix_"+a for a in ARMS), *("break_"+a for a in ARMS))


def forecast(w, x):
    p, q, r = ranks(x)
    eligible = np.flatnonzero((p >= 2) & (q < p))
    flags = []
    for i in range(0, len(eligible), 4096):
        ix = eligible[i:i+4096]
        f = certify(w, x[ix], p[ix], q[ix], r[ix])
        flags.append(ix[f["exact"]])
    ix = np.concatenate(flags)
    a, p, q, r = (v[ix] for v in (x, p, q, r))
    h, d, z, v, state, slope, contrast, g, u, *_ = nominate(w, a, p, q, r)
    n = np.arange(len(ix))
    radius = np.divide(abs(z), abs(v), out=np.full_like(z, np.inf), where=v != 0)
    first = radius.reshape(-1, 160).argmin(1)
    layer, unit = divmod(first, 16)
    pick = lambda a: a[n, layer, unit]
    side = -np.sign(pick(z)*pick(v))
    jump = abs(pick(v))*pick(g)
    # Hypothetical center deficit is unsigned. No knowledge of the actual winner.
    gap = abs((state*contrast).sum(1))
    speed = -side*(slope*contrast).sum(1)
    assert ((jump > speed) & (speed > 0)).all()
    straight = gap/speed
    kinked = (gap+jump*pick(radius))/(jump-speed)
    assert ((straight < d) & (kinked < d)).all()
    nearest = np.where(straight < kinked, -side*straight, side*kinked)
    step = np.sign(nearest)*np.minimum(d, 1.05*abs(nearest))
    gradient = g[n, layer].copy()
    gradient[n, unit] = -np.inf
    lever = (gradient.argmax(1)-unit) % 16
    return a, p, q, r, h, d, first, pick(u), lever, side, straight, kinked, nearest, step


def panel(w, x, torch_check=False):
    a, p, q, r, h, d, site, dose, lever, side, straight, kinked, root, step = forecast(w, x)
    n = np.arange(len(a))
    points = np.stack([a]*10)
    points[1, n, q] += step
    points[2, n, q] -= step
    points[3, n, p] += abs(step)
    points[4, n, p] -= abs(step)
    points[5, n, q] += .95*root
    points[6, n, q] += d
    points[7, n, q] -= d
    points[8, n, q] -= side*straight
    points[9, n, q] += side*kinked
    assert np.all(points.argsort(2) == a.argsort(1))
    y = forward(w, points.reshape(-1, 10)).reshape(points.shape)
    if torch_check:
        tor = logits([w], torch.from_numpy(points.reshape(1, -1, 10)))[0].numpy()
        np.testing.assert_allclose(tor.reshape(points.shape), y, atol=1e-9)
    m = y[:, n, q]-y[:, n, h]
    np.testing.assert_allclose(m[-2:], np.stack([m[0]+abs(m[0])]*2), atol=1e-8)
    assert np.all(m[1] > 0) and np.all(m[5, m[0] < 0] < 0)
    k = y[0].argmax(1)
    old = (k != q) & (k < p)
    ok = y[1:8].argmax(2) == q
    e = old & ok[5] & ok[6]
    hidden = perturb(w, a, site, dose, q, k, True)[0]
    np.testing.assert_array_equal(hidden[:, 0], y[6:8].mean(0).argmax(1) == q)
    shot = np.vstack([ok, hidden[:, 0], hidden[:, 1:].mean(1), hidden[n, lever]])
    before = site//16 < p
    group = np.stack([np.ones(len(a)), before, site//16 == p, site//16 > p, e, e & before,
                      q == k, q != k, k == h, site//16 == q, (site//16 > q) & before])
    fields = np.vstack([np.ones(len(a)), k != q, old, e, k == h, m[0] < 0, side*root > 0,
                        abs(step)/d, abs(step), abs(step) == d, shot*(k != q), (1-shot)*(k == q)])
    assert (len(group), len(fields)) == (len(GROUPS), len(FIELDS))
    return group.astype(float) @ fields.T


def run(b):
    tic = time.perf_counter()
    stats = []
    for j, models in enumerate(weights(b)):
        i = b*COPIES+j
        x = np.random.default_rng([SEED, i]).standard_normal((SIZE, 10))
        stats.append([panel(w, x, j < 8) for w in models])
    total = [time.process_time(), time.perf_counter()-tic, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("path_"+NAMES[b]+".npz"), stats=stats, total=total)
    print("Rank repair", NAMES[b], "CPU_s wall_s peak_KiB", *total, flush=True)


def upper(m):
    # Chernoff inversion for independent heterogeneous raw trials at fixed weights.
    if m == 0:
        return -np.log(.05)
    return brentq(lambda x: m-x + m*np.log(x/m)-np.log(.05), m, 100+2*m)


def report():
    print("Extra exploratory V after low pre-p harm in third panel. Same fixed weights, fresh Gaussian "
          "PCG64 [", SEED, ",i], N", SIZE, "per block. Torch output checks first eight blocks/base. "
          "No outcome exclusions. Move q along shorter of two predicted crossing distances, 5% past "
          "clipped at d, keeping ranks. On side without switch speed a>0. On switch side at radius r "
          "the slope increases by L>a from -a to L-a. Under unsigned center deficit b the two roots are "
          "b/a and (b+rL)/(L-a). Independently verify q-h gain b at both and sign at 95/105% of nearer.")
    print("Path | sigma base group rawN alerts wrong O E fixes and breaks by arm", *ARMS,
          ". Then E precision, k=h, chosen switch side, mean step/d, mean abs step, clipped, "
          "net per million raw q/opposite/pPlus/pMinus/below/hidden/sham/lever. One-sided 95% Chernoff "
          "upper on q,hidden breaks per million conditional on evaluated weights. Counts for sham are "
          "means over 15. farPlus and farMinus=q±d. Hidden and q interventions not norm matched.")
    print("Benefit | signed q net difference per million vs opposite,pPlus,pMinus,below. "
          "Then hidden net difference vs same-time sham and highest other q-h leverage.")
    saved = []
    for name in NAMES:
        with np.load(HERE/("path_"+name+".npz")) as z:
            saved.append(z["stats"])
            print("Rank repair", name, "CPU_s wall_s peak_KiB", *z["total"])
    saved = np.stack(saved)
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), (B, len(NAMES)))
    bs = np.concatenate((np.ones_like(bs[:1]), bs)).astype(float)
    for s, sigma in enumerate(SIGMAS):
        for i, name in enumerate((*NAMES, "all")):
            sl = slice(None) if name == "all" else slice(i, i+1)
            wt = bs[:, sl].reshape(B+1, -1)
            total = wt.shape[1]*SIZE
            pm = 1e6/total
            arr = mean(wt, saved[sl, :, s].reshape(-1, len(GROUPS), len(FIELDS)))
            for group, values in zip(GROUPS, arr.transpose(1, 0, 2)):
                if name != "all" and group not in ("V", "before"):
                    continue
                z = dict(zip(FIELDS, values.T))
                count = z["n"]
                effects = {k: pm*(z["fix_"+k]-z["break_"+k]) for k in ARMS}
                print("Path", sigma, name, group, total, *map(int, values[0, :4]),
                      *np.round(values[0, 10:], 2),
                      show(*(z[k]/count for k in ("E", "rival", "flipSide", "frac", "amount", "clipped")),
                           *(effects[k] for k in (*ARMS[:5], *ARMS[-3:]))),
                      *(round(pm*upper(z["break_"+k][0]), 5) for k in ("q", "hidden")))
                if name == "all":
                    print("Benefit", sigma, group, show(*(effects["q"]-effects[k] for k in ARMS[1:5]),
                                                      *(effects["hidden"]-effects[k] for k in ARMS[-2:])))
    print("Rank report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        report()
    elif sys.argv[1] == "--check":
        from az.model import load, noisy
        x = np.random.default_rng([318221, 0]).standard_normal((SIZE, 10))
        w = noisy(load("example"), .002, 1, 8177948)[0]
        a = panel(w, x, True)
        assert a[0, 0] > 0
        print("PASS both predicted distances, all rank-preserving controls, hidden mean, Torch. "
              "Excluded natural example panel. CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)
    else:
        run(int(sys.argv[1]))
