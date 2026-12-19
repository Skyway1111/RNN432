"""Outcome scoring. Runs only after forecasts for every eligible row in a block."""
import hashlib

import numpy as np
from scipy.special import ndtr, ndtri

from forecast import batched, ranks

ARMS = ("G", "near", "local", "scaled", "pre", "atP", "lever", "eqNear", "eqLocal",
        "oracle", "sham", "scaledSham")
SELECTORS = ("W", "A", "margin", "gap", "proximity", "largest", "position", "none")
TARGETS = ("rows", "wrong", "O", "E", "tieO", "tieE", "preE", "singleE", "pairO")
GROUPS = ("O", "E", "tieO", "tiePair", "tieE", "preE", "atE", "postE", "singleE", "multiE",
          "rankHitE", "rankMissE", "W", "Wwrong", "Wright", "WO", "WE", "unwarnedE",
          "A", "Awrong", "Aright", "AO", "AE", "singleO", "signO", "signHitO", "signMissO")
FIELDS = ("rows", "right", "rankHit", "single", "positive", "peakPre", "peakAt", "peakPost",
          "predPre", "predAt", "predPost", "match", "matchTime", "matchUnit", "matchNear",
          "matchLocal", "matchScaled", "switch", "active", "signRows", "signRight", "sseJ",
          "normJ", "maeJ", "J", "Jhat", "nearExact", "marginUp", "sseG", "normG", "doseG",
          *ARMS, *("pair_"+k for k in ARMS))


def forward(w, x):
    out = np.empty((len(x), 10))
    for i in range(0, len(x), 8192):
        a = x[i:i+8192]
        h = np.maximum(0, a[:, :1]*w.Wi)
        for v in a[:, 1:].T:
            z = h @ w.Wh.T
            z += v[:, None]*w.Wi
            h = np.maximum(z, 0, out=z)
        out[i:i+len(a)] = h @ w.Wo.T
    return out


def tie_input(x, p, q, r):
    n = np.arange(len(p))
    a, b, c = [-np.log(ndtr(-x[n, j])) for j in (p, q, r)]
    upper = a-b < b-c
    d = np.minimum(a-b, b-c)
    tie = x.copy()
    tie[n, q] = np.where(upper, -ndtri(np.exp(d-b)), x[n, r])
    tie[n, p] = np.where(upper, tie[n, q], -ndtri(np.exp(2*d-a)))
    return tie


def endpoints(x, q, d):
    a = np.stack([x]*3)
    n = np.arange(len(q))
    a[0, n, q] -= d
    a[2, n, q] += d
    return a


def truth(w, x, p, q, r, k, f):
    """Exact local Jensen gaps and propagation, for scoring only."""
    n = np.arange(len(x))
    a = endpoints(x, q, f["d"])
    assert np.all((a[0, n, q] > x[n, r]) & (a[2, n, q] < x[n, p]))
    z = np.empty((3, len(x), 10, 16))
    h = np.zeros((3, len(x), 16))
    for t in range(10):
        z[:, :, t] = h @ w.Wh.T + a[:, :, t, None]*w.Wi
        h = np.maximum(z[:, :, t], 0)
    out = h @ w.Wo.T
    assert np.array_equal(out[1].argmax(1), k)
    m = out[:, n, q]-out[:, n, k]
    pair = (m[0] > 0) & (m[1] < 0) & (m[2] > 0)
    full = (out[0].argmax(1) == q) & (out[2].argmax(1) == q)
    tie = forward(w, tie_input(x, p, q, r)).argmax(1) == q
    mid = (z[0]+z[2])*.5
    u = np.where((z[0] > 0) != (z[2] > 0), np.minimum(abs(z[0]), abs(z[2]))*.5, 0.)
    # Use endpoint mean preactivation vs center. Even a local switch can propagate through other gates.
    secant = (z[1] > 0).astype(float)
    cross = (mid > 0) != (z[1] > 0)
    l, b = mid[cross], z[1][cross]
    secant[cross] = (np.maximum(l, 0)-np.maximum(b, 0))/(l-b)
    v = w.Wo[q]-w.Wo[k]
    terms = np.empty_like(u)
    for t in range(9, -1, -1):
        terms[:, t] = v*u[:, t]
        if t:
            v = (v*secant[:, t]) @ w.Wh
    j = (m[0]+m[2])*.5-m[1]
    np.testing.assert_allclose(terms.sum((1, 2)), j, atol=1e-9, rtol=1e-10)
    changed = ((z[0] > 0) != (z[1] > 0)) | ((z[1] > 0) != (z[2] > 0))
    changed = changed.reshape(-1, 160)
    best, near = f["site"][:, :2].T
    single = (changed.sum(1) == 1) & changed[n, near]
    same = single & (k == f["h"])
    np.testing.assert_allclose(f["near_c"][same], j[same], atol=1e-9, rtol=1e-10)
    peak = terms.reshape(-1, 160).argmax(1)
    pos = terms.reshape(-1, 160)[n, peak] > 0
    dose = u.reshape(-1, 160)[n, peak]*pos
    return dict(j=j, m=m[1], peak=peak, positive=pos, dose=dose, full=full, pair=pair,
                single=single, tie=tie, switched=(u.reshape(-1, 160)[n, best] > 0))


def patch(w, x, q, k, f, oracle, oracle_dose):
    """Counterfactuals at fixed center. All 15 other units at the nominated time."""
    n = np.arange(len(x))
    site, dose = f["site"].T, f["dose"].T
    when, who = divmod(site[0], 16)
    alt = (who + np.arange(1, 16)[:, None]) % 16
    shams = when*16+alt
    scale = w.Wo.std(0)
    v = np.broadcast_to(dose[0], shams.shape)
    where = np.vstack((site, site[1:3], oracle, shams, shams))
    size = np.vstack((dose, dose[0], dose[0], oracle_dose, v, v*scale[who]/scale[alt]))
    assert where.shape == size.shape
    rows, times = np.indices(where.shape)
    h = np.zeros((*size.shape, 16))
    for t in range(10):
        h = np.maximum(h @ w.Wh.T + x[:, t, None]*w.Wi, 0)
        active = where//16 == t
        h[rows[active], times[active], where[active] % 16] += size[active]
    out = h @ w.Wo.T
    margins = out[:, n, q]-out[:, n, k]

    def collapse(a):
        return np.vstack((a[:10], a[10:25].mean(0), a[25:].mean(0)))

    return collapse(out.argmax(2) == q), collapse(margins > 0), margins[0]


def subset(a, take):
    return {k: v[take] for k, v in a.items()}


def score(w, x, p, q, r, k, f):
    """Only O or A needs counterfactual replay. Outside W the W policy never edits."""
    old = (k != q) & (k < p)
    keep = old | f["free"]
    a = np.flatnonzero(keep)
    x, p, q, r, k, inside = (z[a] for z in (x, p, q, r, k, old))
    f = subset(f, a)
    oc = truth(w, x[inside], p[inside], q[inside], r[inside], k[inside], subset(f, inside))

    def scatter(v):
        z = np.zeros(len(a), dtype=v.dtype)
        z[inside] = v
        return z

    t = {key: scatter(val) for key, val in oc.items()}
    e, pair, tie = t["full"], t["pair"], t["tie"]
    single, pos, peak = t["single"], t["positive"], t["peak"]
    warn, free = f["warn"], f["free"]
    best, near, local, scaled = f["site"][:, :4].T
    on = f["on"]
    match = (peak == best) & pos & on
    rank_hit = k == f["h"]
    before, at, after = [(op(peak//16, p) & pos) for op in (np.less, np.equal, np.greater)]
    hat = [(op(best//16, p) & on) for op in (np.less, np.equal, np.greater)]
    sign = (np.abs(t["j"]) > 1e-8)
    groups = np.stack([inside, e, tie, tie & pair, tie & e, before & e, at & e, after & e,
                       single & e, ~single & e, rank_hit & e, ~rank_hit & e,
                       warn, warn & (q != k), warn & (q == k), warn & inside, warn & e,
                       ~warn & e, free, free & (q != k), free & (q == k), free & inside, free & e,
                       single, sign, sign & rank_hit, sign & ~rank_hit])
    blocks = []
    for i in range(0, len(a), 1024):
        sl = slice(i, i+1024)
        blocks.append(patch(w, x[sl], q[sl], k[sl], subset(f, sl), peak[sl], t["dose"][sl]))
    full, cmp, m = [np.concatenate(z, axis=-1) for z in zip(*blocks)]
    delta = m-t["m"]
    err = f["j"]-t["j"]
    fields = np.vstack([np.ones(len(a)), q == k, rank_hit, single, pos, before, at, after, *hat,
                        match, (peak//16 == best//16) & pos & on, (peak % 16 == best % 16) & pos & on,
                        (near == peak) & pos, (local == peak) & pos, (scaled == peak) & pos,
                        t["switched"] & on, on, sign, sign & (t["j"]*f["j"] > 0),
                        err**2, t["j"]**2, abs(err), t["j"], f["j"],
                        abs(t["j"]-f["near_c"]) < 1e-8, delta > 1e-8,
                        (delta-f["peak"])**2, delta**2, f["dose"][:, 0], *full, *cmp])
    assert (len(groups), len(fields)) == (len(GROUPS), len(FIELDS))
    # Exact attributes and pair effects only have meaning in O or its subsets.
    result = groups.astype(float) @ fields.T
    event = np.zeros((6, len(keep)), dtype=bool)
    event[:, a] = [e, tie, tie & e, before & e, single & e, pair]
    sites = np.stack([np.bincount(site[mask], minlength=160) for site, mask in (
        (peak, e), (best, e & on), (peak, e & match), (best, warn), (peak, e & warn & match))])
    return result, event, sites


def selection(p, q, k, f, event):
    w = f["warn"]
    slots = np.arange(len(w))
    cut = w.sum()

    def take(score):
        return np.isin(slots, np.argsort(score, kind="stable")[:cut])

    masks = np.stack([w, f["free"], take(f["folded"]), take(f["d"]), take(f["radius"]/f["d"]),
                      take(-f["dose"][:, 2]), take(q-10*p), np.ones_like(w)])
    assert np.all(masks[2:-1].sum(1) == cut)
    labels = np.vstack([np.ones_like(w), q != k, (q != k) & (k < p), *event])
    return masks.astype(float) @ labels.T


def analyze(w, x):
    p, q, r = ranks(x)
    eligible = (q < p) & (p >= 2)
    inputs = (x[eligible], p[eligible], q[eligible], r[eligible])
    f = batched(w, *inputs)
    # Commit all blind choices and doses to a digest before any output evaluation.
    digest = hashlib.sha256()
    for v in f.values():
        digest.update(v.tobytes())
    k = forward(w, x).argmax(1)
    outcome, event, sites = score(w, *inputs, k[eligible], f)
    select = selection(p[eligible], q[eligible], k[eligible], f, event)
    assert outcome[0, 0] == select[-1, 2] and outcome[1, 0] == select[-1, 3]
    return dict(raw=np.array([len(x), (q != k).sum()]), select=select, outcome=outcome,
                sites=sites, forecast_digest=digest.hexdigest())
