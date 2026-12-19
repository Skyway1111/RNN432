"""True-gap references and rank-preserving paired interventions on lost winners."""
import numpy as np
from scipy.special import ndtr, ndtri

from recheck import METHODS, SURV, orient

GAP, REPLAY = 318213, 318214
STRATA = np.array([8, 16, 24, 16])
WIDTH = -np.diff(SURV, append=0)
BIN = np.repeat(np.arange(4), STRATA)
MASS = WIDTH[BIN]/STRATA[BIN]
SHIFT = np.arange(len(BIN)) - (STRATA.cumsum()-STRATA)[BIN]
GROUPS = ("all", "lower", "upper", "W0", "warn", "clear", "demote", "runner", "q,r<p", "lowerWin",
          "upperWin", "warnDemote", "warnRunner", "predictP", "predictR", "predictOther", "predictOld",
          "warnStay", "warnLeave", "missLeave", "return", "first04", "first15", "first50", "lost50")
LOSS = ("toP", "toR", "toOther", "toMate", "hitW", "hitM", "hitO", "toOld", "pairRestore", "fullRestore",
        "oldPair", "oldFull", "drift", "interaction", "gateP", "suffix", "swapDelta", "oldR", "oldLast")
FIELDS = ("mass", "ref", "var", *("bias"+k for k in METHODS), *("mse"+k for k in METHODS),
          "leaves", "comesBack", *LOSS)


def classify(w, x):
    pred = np.empty(len(x), dtype=int)
    for start in range(0, len(x), 8192):
        a = x[start:start+8192]
        h = np.maximum(0, a[:, :1]*w.Wi)
        for t in range(1, 10):
            z = h @ w.Wh.T
            z += a[:, t:t+1]*w.Wi
            h = np.maximum(z, 0, out=z)
        pred[start:start+8192] = (h @ w.Wo.T).argmax(1)
    return pred


def paired(w, inputs, p, q, k):
    """Split the q-k margin change into common position drift and order-dependent terms."""
    row = np.arange(len(p))
    swap = inputs.copy()
    swap[:, row, q], swap[:, row, k] = inputs[:, row, k], inputs[:, row, q]
    x = np.stack([inputs, swap])
    st = np.zeros((*x.shape[:-1], 16))
    path = []
    for v in np.moveaxis(x, -1, 0):
        z = st @ w.Wh.T + v[..., None]*w.Wi
        path.append(z)
        st = np.maximum(z, 0)
    logits = st @ w.Wo.T
    m = logits[:, :, row, q]-logits[:, :, row, k]
    da, db = m[:, 0]-m[:, 1]
    # Pull each margin back through suffix ReLU secants between the two heights.
    v = np.stack([w.Wo[q]-w.Wo[k]]*2)
    dh = np.empty_like(v)
    for t in range(9, -1, -1):
        hi, lo = path[t][:, 0], path[t][:, 1]
        at = p == t
        dh[:, at] = np.maximum(hi[:, at], 0)-np.maximum(lo[:, at], 0)
        past = p < t
        hi, lo = hi[:, past], lo[:, past]
        g = (hi > 0).astype(float)
        flip = (hi > 0) != (lo > 0)
        g[flip] = (np.maximum(hi[flip], 0)-np.maximum(lo[flip], 0))/(hi[flip]-lo[flip])
        v[:, past] = (v[:, past]*g) @ w.Wh
    np.testing.assert_allclose((v*dh).sum(-1), [da, db], rtol=1e-10, atol=1e-9)
    common, interaction = (da+db)/2, (da-db)/2
    gate = ((v[0]+v[1])*(dh[0]-dh[1])).sum(-1)/4
    suffix = ((v[0]-v[1])*(dh[0]+dh[1])).sum(-1)/4
    np.testing.assert_allclose(gate+suffix, interaction, rtol=1e-10, atol=1e-9)
    return common, interaction, gate, suffix, db


def intervene(w, x, p, q, k):
    """Move the maximum closer to the second without changing any input ranks."""
    row = np.arange(len(p))
    lo = x.copy()
    lo[row, p] = -ndtri(ndtr(-x[row, q])**.75 * ndtr(-x[row, p])**.25)
    assert np.all(lo[row, p] > lo[row, q])
    h = np.zeros((len(lo), 16))
    for v in lo.T:
        h = np.maximum(h @ w.Wh.T + v[:, None]*w.Wi, 0)
    out = h @ w.Wo.T
    restored = out[row, q] > out[row, k]
    full = out.argmax(1) == q
    old = (q < p) & (k < p)
    terms = np.zeros((5, len(x)))
    if old.any():
        terms[:, old] = paired(w, np.stack([x[old], lo[old]]), p[old], q[old], k[old])
    return old, restored, full, old & restored, old & full, *terms


def reference(w, f, l, rng):
    u = (SHIFT + rng.random((len(l.q), 2, len(BIN))))/STRATA[BIN]
    decay = np.cbrt(SURV[BIN]-WIDTH[BIN]*u).reshape(len(l.q), -1)
    x = np.repeat(f.x[l.face, None, :], decay.shape[1], axis=1)
    row = np.arange(len(l.q))
    for pos, move in ((l.p, decay**2), (l.q, decay)):
        x[row, :, pos] = -ndtri(ndtr(-f.x[l.face, pos, None])*move)
    pred = classify(w, x.reshape(-1, 10)).reshape(decay.shape)
    ref = (pred == l.q[:, None]).reshape(u.shape) @ MASS
    return ref, pred, x


def diagnostics(w, f, first, rng):
    l = orient(f)
    est, selected, rival, wins, stop = first
    W, _, M, O = rival
    initial = wins[0]
    flag = selected[0]
    demote = l.q < l.p
    leaves = initial & ~wins.all(0)
    back = initial & ((~wins[1] & wins[2]) | (~wins[2] & wins[3]))
    group = np.stack([np.ones_like(flag), ~l.upper, l.upper, initial, flag, initial & ~flag,
                      initial & demote, initial & ~demote, initial & demote & (l.r < l.p),
                      initial & ~l.upper, initial & l.upper, flag & demote, flag & ~demote,
                      flag & (W == l.p), flag & (W == l.r), flag & (W != l.p) & (W != l.r),
                      flag & demote & (W < l.p), flag & ~leaves, flag & leaves, ~flag & leaves, back,
                      stop == 1, stop == 2, (stop == 3) & wins[-1], ~wins.any(0)])
    ref, pred, x = reference(w, f, l, rng)
    a, b = est - ref[:, 0], est - ref[:, 1]
    # Only actual departures of initial winners enter the position intervention.
    u, v = np.nonzero((pred != l.q[:, None]) & initial[:, None])
    k, q, p, r = pred[u, v], l.q[u], l.p[u], l.r[u]
    tr = intervene(w, x[u, v], p, q, k)
    old = tr[0]
    changes = [k == p, k == r, (k != p) & (k != r), k == l.c[u], k == W[u], k == M[u], k == O[u],
               *tr, old & (k == r), old & (p == 9)]
    mass = MASS[v % len(BIN)]/2
    part = np.stack([np.bincount(u, mass*z, minlength=len(l.q)) for z in changes])
    np.testing.assert_allclose(part[:3].sum(0), initial*(1-ref.mean(1)), atol=1e-12)
    stats = np.vstack([np.ones(len(l.q)), ref.mean(1), ((ref[:, 0]-ref[:, 1])/2)**2,
                       (a+b)/2, a*b, leaves, back, part])
    assert stats.shape == (len(FIELDS), len(l.q)) and len(group) == len(GROUPS)
    weights = f.mass[l.face]/2
    return (group*weights) @ stats.T, weights @ ref
