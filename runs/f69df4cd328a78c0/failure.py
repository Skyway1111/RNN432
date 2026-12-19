"""Post hoc accounting on O. Keep the original forecasts, then substitute one oracle quantity at a time."""
import hashlib
import resource
import sys
import time

import numpy as np

from forecast import backward, batched, nominate, ranks
from measure import FIELDS, GROUPS, endpoints, forward, subset
from report import B, mean, show
from trial import BOOT, COPIES, HERE, NAMES, SIGMAS, inputs, weights

GROUP = ("O", "h=k", "h!=k", "WO", "E", "WE", "missedE", "h=k/E", "h!=k/E", "singleE", "multiE")
COL = ("n", "warn", "h=k", "SSE", "norm", "unseen", "miss", "both", "rank", "absent", "more",
       "first", "kOnly", "Ronly", "Wk", "WhExact", "pick", "pickK", "pickU", "pickKU",
       "sign", "signG", "signK", "signHExact", "peakNoChange", "pre")


def analyze(w, x, expected=None):
    p, q, r = ranks(x)
    eligible = (q < p) & (p >= 2)
    x, p, q, r = (v[eligible] for v in (x, p, q, r))
    f = batched(w, x, p, q, r)
    if expected is not None:
        tag = hashlib.sha256()
        for val in f.values():
            tag.update(val.tobytes())
        assert tag.hexdigest() == expected
    out = forward(w, x)
    k = out.argmax(1)
    old = (q != k) & (k < p)
    x, p, q, r, k, out = (v[old] for v in (x, p, q, r, k, out))
    f = subset(f, old)
    h, d, z, v, _, slope, _, gh, u, c, site, on = nominate(w, x, p, q, r)
    gk = backward(w, z, w.Wo[q]-w.Wo[k])
    n = np.arange(len(x))
    points = endpoints(x, q, d)[[0, 2]]
    state = np.zeros((2, len(n), 16))
    residual, local, delta = np.empty((3, *z.shape))
    for t in range(10):
        y = state @ w.Wh.T + points[:, :, t, None]*w.Wi
        state = np.maximum(y, 0)
        a, mid = z[:, t], y.mean(0)
        residual[:, t] = (state-y*(a > 0)).mean(0)
        local[:, t] = np.where((y[0] > 0) != (y[1] > 0), np.minimum(abs(y[0]), abs(y[1]))/2, 0.)
        delta[:, t] = np.divide(np.maximum(mid, 0)-np.maximum(a, 0), mid-a,
                                out=(a > 0).astype(float), where=(mid > 0) != (a > 0))
    end = state @ w.Wo.T
    e = (end.argmax(2) == q).all(0)
    contrast = lambda a, b: a[..., n, q]-a[..., n, b]
    Jh, Jk = [contrast(end.mean(0)-out, s) for s in (h, k)]
    reduce = lambda a: a.sum((1, 2))
    # Alternative exact identity with fixed center masks, all upstream change now in residual.
    np.testing.assert_allclose(reduce(residual*gh), Jh, atol=1e-9)
    np.testing.assert_allclose(reduce(residual*gk), Jk, atol=1e-9)
    err = f["j"]-Jk
    parts = np.stack((reduce(c*(residual == 0)), -reduce(residual*gh*(u == 0)),
                      reduce((u-residual)*gh*((u > 0) & (residual > 0))), Jh-Jk))
    np.testing.assert_allclose(parts.sum(0), err, atol=1e-8)
    first_err = f["near_c"]-Jk
    khat = reduce(gk*u)
    # The ground-truth site is still defined by the parent's Jensen/propagated-secant identity.
    vout = w.Wo[q]-w.Wo[k]
    exact = np.empty_like(local)
    for t in range(9, -1, -1):
        exact[:, t] = local[:, t]*vout
        vout = (vout*delta[:, t]) @ w.Wh
    np.testing.assert_allclose(reduce(exact), Jk, atol=1e-9)
    peak = exact.reshape(-1, 160).argmax(1)
    row = lambda a, s: a.reshape(-1, 160)[n, s]
    same = lambda a: (a.reshape(-1, 160).argmax(1) == peak) & (row(a, peak) > 0) & (row(exact, peak) > 0)
    # Mask at both ends is compared with center, not just against the opposite endpoint.
    changed = residual > 0
    single = (reduce(changed) == 1) & row(changed, f["site"][:, 1])
    lift = d*np.einsum("ij,ij->i", slope, w.Wo[q]-w.Wo[k])+2*reduce(gk*u*(z*v < 0))
    Wk = np.minimum(lift, 2*khat-lift) > abs(contrast(out, k))
    Wh = contrast(end-out, h).min(0) > f["folded"]
    sign = abs(Jk) > 1e-8
    warn = f["warn"]
    key = (h == k)
    groups = np.stack((np.ones_like(e), key, ~key, warn, e, warn & e, ~warn & e, key & e,
                       ~key & e, single & e, ~single & e))
    fields = np.vstack((np.ones(len(x)), warn, key, err**2, Jk**2, *(err*parts), parts[0]**2,
                        (err-parts[0])**2, first_err**2, (khat-Jk)**2, (Jh-Jk)**2, Wk, Wh, same(c),
                        same(gk*u), same(gh*local), same(gk*local), sign, sign & (Jk*f["j"] > 0),
                        sign & (Jk*khat > 0), sign & (Jk*Jh > 0), on & ~row(changed, site),
                        (peak//16 < p) & (row(exact, peak) > 0)))
    assert len(groups) == len(GROUP) and len(fields) == len(COL)
    return groups.astype(float) @ fields.T


def run(b):
    tic = time.perf_counter()
    with np.load(HERE/(NAMES[b]+".npz")) as a:
        forecast_hash, outcomes = a["forecast_digest"], a["outcome"]
    stats = []
    for j, models in enumerate(weights(b)):
        x = inputs(COPIES*b+j)
        stats.append([analyze(w, x, forecast_hash[j, s]) for s, w in enumerate(models)])
    stats = np.array(stats)
    for k in ("O", "E", "WE", "WO", "singleE"):
        for a, c in (("n", "rows"), ("SSE", "sseJ"), ("pick", "match"), ("signG", "signRight")):
            np.testing.assert_allclose(stats[:, :, GROUP.index(k), COL.index(a)],
                                       outcomes[:, :, GROUPS.index(k), FIELDS.index(c)], atol=1e-7)
    total = [time.process_time(), time.perf_counter()-tic, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("failure_"+NAMES[b]+".npz"), stats=stats, total=total)
    print("Accounting", NAMES[b], "CPU_s wall_s peak_KiB", *total, flush=True)


def report():
    print("Post hoc primary O diagnostics. All blind forecast hashes replayed before output checks. "
          "Keep masks A=1[z>0] at center. R_t=mean over sides of ReLU(z_t(side))-A_t z_t(side). "
          "Exactly J_h=sum g_h R by induction, where h is rank proposal and g_h center adjoint. "
          "Error Jhat-J_k=sum g_h(Uhat-R) + J_h-J_k. Split first term by Uhat-only, R-only and shared "
          "positive residuals. An endpoint with unchanged mask may have flipped twice in between.")
    print("Parts | sigma group n, shares E[error*part]/E[error²] for Uhat-only R-only shared rank, "
          "then squared Uhat-only/error², MSE relative to Jhat after dropping Uhat-only, nearest site "
          "alone, substituting actual k, substituting exact J_h, fraction picked without mask change. "
          "Signed shares can exceed one.")
    print("Oracle | group n, rank hit, warning/Wk/WhExact, exact site match with original, k only, "
          "exact local Jensen gaps only, both k and exact gaps (still center transport), sign accuracy "
          "for original, k only, J_h. Wk uses true k in tangent and margin. WhExact uses actual "
          "two-side lifts on q-h. Neither is deployable. Site match on O includes no positive term as miss.")
    raw = []
    for name in NAMES:
        with np.load(HERE/("failure_"+name+".npz")) as z:
            print("Accounting", name, "CPU_s wall_s peak_KiB", *z["total"])
            raw.append(z["stats"])
    raw = np.concatenate(raw)
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), (B, len(NAMES)))
    w = np.concatenate((np.ones_like(bs[:1]), bs)).astype(float).reshape(B+1, -1)
    for s, sigma in enumerate(SIGMAS):
        stats = mean(w, raw[:, s])
        for tag, a in zip(GROUP, stats.transpose(1, 0, 2)):
            d = dict(zip(COL, a.T))
            print("Parts", sigma, tag, int(d["n"][0]), show(*(d[k]/d["SSE"] for k in COL[5:14]),
                                                           d["peakNoChange"]/d["n"]))
            print("Oracle", sigma, tag, int(d["n"][0]), show(*(d[k]/d["n"] for k in ("h=k", "warn", *COL[14:20])),
                                                            *(d[k]/d["sign"] for k in COL[21:24])))
    print("Accounting report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        report()
    elif sys.argv[1] == "--check":
        from az.model import load, noisy
        a = analyze(noisy(load("example"), .002, 1, 8177948)[0], inputs(0, 318221))
        assert np.isfinite(a).all()
        print("PASS both center residual and exact Jensen identities. Excluded example panel CPU_s peak_KiB",
              time.process_time(), resource.getrusage(0).ru_maxrss)
    else:
        run(int(sys.argv[1]))
