"""Independent PyTorch replay. Forward-mode site ablation contributions vs backward propagation."""
import resource
import sys
import time

import numpy as np
import torch as th

from az.model import logits
from checks import gauge
import estimate
from measure import FIELDS, GROUPS, TARGETS
from trial import COPIES, HERE, NAMES, N, inputs, weights


def trajectory(w, x):
    wi, wh, wo = w
    h = x.new_zeros(len(x), 16)
    pres, states = [], []
    for u in x.T:
        z = h @ wh.T + u[:, None]*wi
        h = z.relu()
        pres.append(z)
        states.append(h)
    return pres, states


def predict(w, x, p, q, r):
    wi, wh, wo = w
    n = th.arange(len(q))
    competitor = x.clone()
    competitor[th.arange(10) >= p[:, None]] = -th.inf
    competitor[n, q] = -th.inf
    h = competitor.argmax(1)
    d = .75*th.minimum(x[n, p]-x[n, q], x[n, q]-x[n, r])
    pres, states = trajectory(w, x.detach().requires_grad_())
    contrast = wo[q]-wo[h]
    adj = th.stack(th.autograd.grad(states[-1], states, contrast), 1)
    z = th.stack(pres, 1).detach()
    v = th.zeros_like(z)
    for t in range(10):
        v[q == t, t] = wi
        if t:
            v[:, t] += (v[:, t-1]*(z[:, t-1] > 0)) @ wh.T
    # Direct convex residual on independent frozen-mask affine preactivations.
    vel = d[:, None, None]*v
    left, right = [(z+dv).relu()-th.where(z > 0, z+dv, 0.) for dv in (-vel, vel)]
    term = (left+right)*adj/2
    site = term.flatten(1).argmax(1)
    dose = ((left+right)/2).flatten(1)[n, site]*(term.flatten(1)[n, site] > 0)
    tangent = (vel[:, -1]*(z[:, -1] > 0)*contrast).sum(1)
    lift = th.minimum((left*adj).sum((1, 2))-tangent, (right*adj).sum((1, 2))+tangent)
    folded = (z[:, -1].relu()*contrast).sum(1).abs()
    return th.stack([d, site, dose, lift > folded, lift > 0, term.sum((1, 2))], 1)


def edit(w, x, site, dose, q):
    wi, wh, wo = w
    n = th.arange(len(q))
    targets = (site[:, None]+th.arange(16)) % 16
    h = x.new_zeros(len(q), 16, 16)
    for t in range(10):
        h = (h @ wh.T + x[:, t, None, None]*wi).relu()
        h[n[:, None], th.arange(16), targets] += (dose*(site//16 == t))[:, None]
    return (h @ wo.T).argmax(2) == q[:, None]


def oracle(w, z, q, k):
    """Transport all 160 origin vectors to readout in forward time."""
    wi, wh, wo = w
    z0, zl, zr = z
    J = z0.new_zeros(len(q), 160, 16)
    for t in range(10):
        a, b, c = (v[:, t] for v in (z0, zl, zr))
        mid = (b+c)/2
        u = ((b.relu()+c.relu())/2-mid.relu()).clamp_min(0.)
        vs = th.where((a > 0) == (mid > 0), (a > 0).double(),
                      (a.relu()-mid.relu())/(a-mid))
        J = (J @ wh.T)*vs[:, None]
        J[:, 16*t:16*(t+1)] = th.diag_embed(u)
    return (J*(wo[q]-wo[k])[:, None]).sum(2).argmax(1)


def replay(model, values, out, select, extra=True):
    w = tuple(map(th.from_numpy, model))
    x = th.from_numpy(values)
    r, q, p = x.argsort(1)[:, -3:].T
    eligible = (p >= 2) & (q < p)
    a, pe, qe, re = [z[eligible] for z in (x, p, q, r)]
    result = th.cat([predict(w, a[i:i+4096], pe[i:i+4096], qe[i:i+4096], re[i:i+4096])
                     for i in range(0, len(a), 4096)])
    d, site, dose, warn, free, j = result.T
    site, warn, free = site.long(), warn.bool(), free.bool()
    winner = logits([model], x[None])[0].argmax(1)
    k = winner[eligible]
    old = (k != qe) & (k < pe)
    n = th.arange(int(old.sum()))
    xc = a[old]
    qs, ks = qe[old], k[old]
    points = th.stack([xc]*3)
    points[1, n, qs] -= d[old]
    points[2, n, qs] += d[old]
    z, states = trajectory(w, points.flatten(0, 1))
    y = (states[-1] @ w[2].T).reshape(3, -1, 10)
    both = (y[1:].argmax(2) == qs).all(0)
    margin = y[:, n, qs]-y[:, n, ks]
    paired = (margin[0] < 0) & (margin[1:] > 0).all(0)
    J = margin[1:].mean(0)-margin[0]
    sign = J.abs() > 1e-8
    ids = th.nonzero(old, as_tuple=True)[0][both]

    def check(group, key, v):
        expected = out[GROUPS.index(group), FIELDS.index(key)]
        np.testing.assert_allclose(float(v), expected, rtol=0, atol=1e-8,
                                   err_msg=f"{group} {key}")
    check("E", "rows", both.sum())
    check("O", "rows", old.sum())
    check("O", "signRows", sign.sum())
    check("O", "signRight", ((J*j[old] > 0) & sign).sum())
    assert paired.sum() == select[-1, TARGETS.index("pairO")]
    for flag, tag in [(warn, "W"), (free, "A")]:
        check(tag, "rows", flag.sum())
        check(tag+"E", "rows", flag[ids].sum())
        check(tag+"O", "rows", (old & flag).sum())
        check(tag+"wrong", "rows", (flag & (k != qe)).sum())
    if not extra:
        return
    pick = th.nonzero(old | warn, as_tuple=True)[0]
    success = th.cat([edit(w, a[ix], site[ix], dose[ix], qe[ix]) for ix in pick.split(512)])
    e = th.zeros(len(a), dtype=th.bool)
    e[ids] = True
    for tag, flag in [("E", e), ("O", old), ("W", warn), ("WE", e & warn), ("WO", old & warn),
                      ("Wwrong", warn & (qe != k)), ("Wright", warn & (qe == k))]:
        ok = success[flag[pick]]
        check(tag, "G", ok[:, 0].sum())
        check(tag, "sham", int(ok[:, 1:].sum())/15.)
    if both.any():
        z = th.stack(z, 1).reshape(3, -1, 10, 16)[:, both]
        peak = oracle(w, z, qs[both], ks[both])
        match = (peak == site[ids]) & (dose[ids] > 0)
        check("E", "match", match.sum())
        check("E", "peakPre", (peak//16 < pe[ids]).sum())
        check("E", "peakAt", (peak//16 == pe[ids]).sum())


def reference(model, i, s):
    rng = np.random.default_rng([estimate.TRUTH, i, s])
    halves = np.zeros(2, dtype=int)
    for j in range(estimate.N_REF//16384):
        x = th.from_numpy(rng.standard_normal((16384, 10)))
        r, q, p = x.argsort(1)[:, -3:].T
        take = (q < p) & (p >= 2)
        x, p, q, r = (v[take] for v in (x, p, q, r))
        k = logits([model], x[None])[0].argmax(1)
        old = (k < p) & (k != q)
        x, p, q, r = (v[old] for v in (x, p, q, r))
        n = th.arange(len(x))
        d = .75*th.minimum(x[n, p]-x[n, q], x[n, q]-x[n, r])
        pts = th.stack([x, x])
        pts[0, n, q] -= d
        pts[1, n, q] += d
        hits = (logits([model, model], pts).argmax(2) == q).all(0)
        halves[j*32768//estimate.N_REF] += int(hits.sum())
    return halves


def verify(b, count=COPIES, full=8):
    name = NAMES[b]
    with np.load(HERE/(name+".npz")) as shard:
        out, select, hits = [shard[k] for k in ("outcome", "select", "hits")]
    for j, models in enumerate(weights(b, count)):
        i = COPIES*b+j
        x = inputs(i)
        for s, model in enumerate(models):
            replay(model, x, out[j, s], select[j, s])
            if j == 0:
                gauge(model, x[:4096], 8624207+i)
            if j < full and s:
                np.testing.assert_array_equal(reference(model, i, s-1), hits[j, s-1])
    print("Torch PASS", name, count, "blocks x 3 +", min(count, full), "reference pairs CPU_s wall_s peak_KiB",
          round(time.process_time(), 4), round(time.perf_counter()-start, 4), resource.getrusage(0).ru_maxrss,
          flush=True)


if __name__ == "__main__":
    th.set_num_threads(1)
    start = time.perf_counter()
    if len(sys.argv) > 1:
        verify(*map(int, sys.argv[1:]))
    else:
        for b in range(len(NAMES)):
            verify(b)
        print("Independent Torch checks on all", 3*len(NAMES)*COPIES*N, "raw Gaussian inputs. "
              "Autograd gate forecast counts and sign, E gate peak via 160 origins forward, "
              "arm G and 15 equal-dose shams, first 8 reference pairs/base.")
