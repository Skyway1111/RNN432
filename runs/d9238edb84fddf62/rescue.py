"""Matched-prefix comparator rescue. Run from the repository root with the protocol Python."""
import hashlib
import itertools
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

START = time.monotonic()
DATA = Path("data/models.npz")
C = np.array([7, 6, 1, 8])
MASKS = np.zeros((1820, 16), bool)
MASKS[np.arange(len(MASKS))[:, None], list(itertools.combinations(range(16), 4))] = True
SEEDS = (432401, 432402, 432403, 432404)
np.set_printoptions(precision=4, suppress=True, linewidth=180)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def roles(x, k):
    """Positive-part maximum, excluding one back, excluding two back, second, each minus last."""
    seen = x[:, :k+1]
    y = np.partition(seen, -2, axis=1)
    excl = [np.delete(seen, k-j, axis=1).max(1) for j in (1, 2)]
    top = np.column_stack((y[:, -1], *excl, y[:, -2]))
    return np.maximum(np.maximum(top, 0) - x[:, k, None], 0)


def pairs(n, seed):
    rng = np.random.default_rng(seed)
    rows, kept, drawn = [], 0, 0
    while kept < n:
        z = rng.standard_normal((n-kept, 10))
        drawn += len(z)
        ok = z[(z > 0).sum(1) >= 2]
        kept += len(ok)
        rows.append(ok)
    x = np.vstack(rows)
    i = np.arange(n)
    t = np.sort(rng.integers(3, 8, n))
    a = rng.integers(1, t)
    b = rng.integers(0, a)
    s, m = np.partition(x, -2, axis=1)[:, -2:].T
    r = np.empty_like(x)
    r[i, a], r[i, t] = m, s
    r[(np.arange(10) != a[:, None]) & (np.arange(10) != t[:, None])] = x[x < s[:, None]]
    d = r.copy()
    d[i, a], d[i, t] = s, m
    print(f"pairs seed={seed} n={n} excluded_S<=0={drawn-n} t_counts={np.bincount(t)[3:]} "
          f"gap_q10/50/90={np.quantile(m-s, [.1,.5,.9])}")
    return r, d, a, t, b, m-s


@dataclass
class Net:
    wi: np.ndarray
    wh: np.ndarray
    wo: np.ndarray

    def step(self, h, u):
        return np.maximum(h @ self.wh.T + u[:, None] * self.wi, 0)

    def trace(self, x):
        h = np.zeros((len(x), 16))
        states = []
        for u in x.T:
            h = self.step(h, u)
            states.append(h)
        return np.stack(states, axis=1)


def calibrate(name, n, seed):
    with np.load(DATA) as data:
        raw = Net(*(data[name+"."+k] for k in ("Wi", "Wh", "Wo")))
    x = np.random.default_rng(seed).standard_normal((n, 10))
    h = raw.trace(x)[:, 4:9].reshape(-1, 16)
    f = np.stack([roles(x, k) for k in range(4, 9)], axis=1).reshape(-1, 4)
    scale = np.sqrt(np.mean(h*h, axis=0))
    z = h / scale
    net = Net(raw.wi / scale, raw.wh * scale[None, :] / scale[:, None],
              (raw.wo - raw.wo.mean(0)) * scale)
    decoder = np.linalg.lstsq(z, f, rcond=None)[0]
    r2 = 1 - ((z @ decoder - f)**2).mean(0) / f.var(0)
    assert np.linalg.matrix_rank(decoder) == 4
    assert np.allclose(net.trace(x[:64])[:, 4:9], z[:320].reshape(64, 5, 16))
    print(f"model={name} RMS={scale} iid_role_R2_in_sample={r2}")
    return net, decoder


def select(v, index):
    return v[..., np.arange(len(index)), index]


class Swap:
    """R is the target. D is the full donor prefix being repaired. k is zero-based, inclusive."""
    def __init__(self, net, data, blocked, only_t=False):
        r, d, self.a, self.t, b, self.g = data
        self.net, self.blocked = net, blocked
        self.i = np.arange(len(r))
        self.k = self.t + 1
        self.groups = [(slice(*np.searchsorted(self.k, [j, j+1])), j) for j in np.unique(self.k)]
        if blocked:
            r, d = r.copy(), d.copy()
            r[self.i, b] = d[self.i, b] = r[self.i, self.a] + self.g
        if only_t:
            r, d = r.copy(), d.copy()
            r[self.i, self.a] = d[self.i, self.a] = d[self.i, self.a] + self.g/2
            assert np.all((r == d) | (np.arange(10) == self.t[:, None]))
        self.x = d
        self.yr, self.yd = (self.a, self.t) if blocked else (self.t, self.a)
        assert (r.argsort(1)[:, -2] == self.yr).all() and (d.argsort(1)[:, -2] == self.yd).all()
        assert ((r == d) | (np.arange(10) <= self.k[:, None])).all()
        hr = net.trace(r)
        self.hd = net.trace(d)
        self.r, self.d = (v[self.i, self.k] for v in (hr, self.hd))
        self.lr, self.ld = (v[:, -1] @ net.wo.T for v in (hr, self.hd))
        self.delta = self.r - self.d
        self.diff = self.ld - self.lr
        self.md = self.margin(self.diff)
        self.base = self.md**2
        self.ideal = np.zeros((len(r), 4))
        if not only_t:
            if not blocked:
                self.ideal[:, 1] = self.g
                self.ideal[:, 2] = -self.g * (self.a == self.t-1)
            for sl, j in self.groups:
                assert np.allclose(roles(r[sl], j) - roles(d[sl], j), self.ideal[sl])
        assert np.allclose(self.replay(self.r), self.lr) and np.allclose(self.replay(self.d), self.ld)

    def margin(self, logits):
        return select(logits, self.a) - select(logits, self.t)

    def replay(self, state, audit=False):
        out = np.empty((*state.shape[:-1], 10))
        changes = np.zeros(len(self.i), int)
        for sl, k in self.groups:
            h = state[..., sl, :]
            for j in range(k+1, 10):
                h = self.net.step(h, self.x[sl, j])
                if audit:
                    changes[sl] += ((h > 0) != (self.hd[sl, j] > 0)).sum(1)
            out[..., sl, :] = h @ self.net.wo.T
        return (out, changes) if audit else out

    def loss(self, logits):
        return self.margin(logits - self.lr)**2

    def best_four(self, name):
        errors = []
        for masks in np.array_split(MASKS, 32):
            logits = self.replay(self.d + self.delta * masks[:, None])
            errors.extend(self.loss(logits).mean(1))
        q = 1 - np.array(errors) / self.base.mean()
        controls = {}
        allowed = {"best4": np.ones(len(MASKS), bool)}
        if name == "example":
            allowed["disjoint4"] = ~MASKS[:, C].any(1)
        for key, keep in allowed.items():
            j = np.argmax(np.where(keep, q, -np.inf))
            controls[key] = MASKS[j]
            print(f"dev_record {key} of {keep.sum()}={np.flatnonzero(MASKS[j])} Q={q[j]:.5f}")
        singles = np.eye(16, dtype=bool)
        for label in ("best1", "within_C"):
            masks = singles
            if label == "within_C":
                if name != "example":
                    continue
                subsets = np.array(list(itertools.product([0, 1], repeat=4)))[1:]
                masks = (subsets @ singles[C]).astype(bool)
            q = 1 - self.loss(self.replay(self.d + self.delta * masks[:, None])).mean(1) / self.base.mean()
            controls[label] = masks[q.argmax()]
            print(f"dev_record exploratory {label}={np.flatnonzero(controls[label])} Q={q.max():.5f}")
        return controls


def estimate(values, den=None, offset=0):
    """Estimate and paired influence values for ratios (also means)."""
    den = np.ones_like(values, dtype=float) if den is None else den
    q = np.mean(values) / np.mean(den)
    return offset + q, (values - q * den) / np.mean(den)


def quality(loss, base):
    return estimate(-loss, base, 1)


def diff(u, v):
    return u[0]-v[0], u[1]-v[1]


def interval(est):
    val, influence = est
    w = 1.96 * influence.std(ddof=1) / np.sqrt(len(influence))
    return f"{val:.4f}[{val-w:.4f},{val+w:.4f}]"


def signed(c, logits):
    # Positive = new record direction, reversed on blocked pairs.
    orient = -1 if c.blocked else 1
    return [estimate(v * orient > 0) for v in
            (select(logits, c.a), -select(logits, c.t), c.margin(logits))]


def full(c):
    print(f"\n{'BLOCKED' if c.blocked else 'RECORD'} N={len(c.i)} mean_D-R_a/t/m="
          f"{select(c.diff,c.a).mean():.4f}/{select(c.diff,c.t).mean():.4f}/{c.md.mean():.4f} "
          f"rms_m={np.sqrt(c.base.mean()):.4f} sign_a/-t/m=",
          *(interval(x) for x in signed(c, c.diff)))
    dr, dd = c.lr.argmax(1), c.ld.argmax(1)
    print(f"R,D accuracy={(dr==c.yr).mean():.4f},{(dd==c.yd).mean():.4f} "
          f"disagree={(dr!=dd).sum()} R_wrong={(dr!=c.yr).sum()} D_wrong={(dd!=c.yd).sum()}")


def score(c, label, logits):
    error = c.margin(logits - c.lr)
    q = quality(error**2, c.base)
    low = c.g <= .15
    qlow = quality(error[low]**2, c.base[low])
    q10 = quality(((logits - c.lr)**2).sum(1), (c.diff**2).sum(1))
    dr, dd, p = (l.argmax(1) for l in (c.lr, c.ld, logits))
    flip = dr != dd
    wrong = flip & (dr != c.yr)
    a, t, m = signed(c, c.ld - logits)
    print(f"  {label:16} Q={interval(q)} Q10={q10[0]:.4f} sign_a/-t/m={a[0]:.4f}/{t[0]:.4f}/{interval(m)} "
          f"restore={(p[flip]==dr[flip]).mean():.4f} wrong_restore={(p[wrong]==dr[wrong]).sum()}/{wrong.sum()} "
          f"R_task={(p==c.yr).mean():.4f} closer={(error**2<c.base).mean():.4f} "
          f"overshoot={(error*c.md<0).mean():.4f} low_gap_Q={interval(qlow)}")
    return q


def shams(c, basis, size, count, rng, label):
    # Reflect violating components, preserving the norm exactly. Also score the original span.
    losses, legal_losses, illegal = [], [], 0
    sign, restore = [], []
    flip = c.lr.argmax(1) != c.ld.argmax(1)
    for _ in range(count):
        u = rng.standard_normal((len(size), basis.shape[1])) @ basis.T
        u *= (size / norm(u))[:, None]
        bad = c.d + u < 0
        illegal += bad.any(1).sum()
        losses.append(c.loss(c.replay(c.d + u)))
        v = np.where(bad, -u, u)
        assert np.allclose(norm(v), size) and (c.d + v >= 0).all()
        logits = c.replay(c.d + v)
        legal_losses.append(c.loss(logits))
        sign.append(signed(c, c.ld - logits)[2][0])
        restore.append(np.mean(logits.argmax(1)[flip] == c.lr.argmax(1)[flip]))
    raw = quality(np.mean(losses, 0), c.base)
    legal = quality(np.mean(legal_losses, 0), c.base)
    print(f"  random {label} raw_illegal={illegal/len(size)/count:.4f} Q_raw={interval(raw)} "
          f"Q_reflected={interval(legal)} reflected_sign_m={np.mean(sign):.4f} restore={np.mean(restore):.4f}")
    return raw, legal


def derivative(c, h, k, sl):
    """Suffix derivative of l_a-l_t with gates taken from a full forward pass."""
    g = c.net.wo[c.a[sl]] - c.net.wo[c.t[sl]]
    for j in range(9, k, -1):
        g = (g * (h[:, j] > 0)) @ c.net.wh
    return g


def tangent(c, patch, flips, logits):
    """Project onto the local prefix Jacobian and replay a bounded, reachable input edit."""
    parallel, grad = np.empty_like(patch), np.empty_like(patch)
    dx = np.zeros_like(c.x)
    for sl, k in c.groups:
        h = c.hd[sl]
        grad[sl] = derivative(c, h, k, sl)
        jac = np.zeros((len(h), 16, k+1))
        for j in range(k+1):
            jac = c.net.wh @ jac
            jac[:, :, j] = c.net.wi
            jac *= (h[:, j] > 0)[:, :, None]
        move = (np.linalg.pinv(jac, rcond=1e-10) @ patch[sl, :, None])
        parallel[sl] = (jac @ move)[:, :, 0]
        dx[sl, :k+1] = move[:, :, 0]
    frac = np.minimum(1, np.sqrt(2) * c.g / np.maximum(norm(dx), 1e-30))
    x = c.x + dx * frac[:, None]
    reach = c.net.trace(x)
    actual = reach[:, -1] @ c.net.wo.T
    dp = reach[c.i, c.k] - c.d
    lin = (grad * patch).sum(1)
    lin_par = (grad * parallel).sum(1)
    obs = c.margin(logits - c.ld)
    clean = flips == 0
    assert np.allclose(lin[clean], obs[clean], atol=1e-9)
    cost = (patch**2).sum()
    print(f"  tangent orthogonal_energy={((patch-parallel)**2).sum()/cost:.4f} "
          f"bounded_dx={(frac<1).mean():.4f} reachable_relative_error={((patch-dp)**2).sum()/cost:.4f} "
          f"suffix_gate_change={(~clean).mean():.4f}")
    print("  signed share (linear tangent, linear normal, gate change, observed)=",
          *(interval(estimate(-c.md*v, c.base)) for v in (lin_par, lin-lin_par, obs-lin, obs)))
    score(c, "prefix_replay", actual)
    for label, mask in (("low_gap", c.g <= .15), ("fixed_gates", clean), ("adjacent", c.a == c.t-1),
                        ("nonadjacent", c.a != c.t-1)):
        if mask.sum() > 1:
            q = quality(c.loss(logits)[mask], c.base[mask])
            print(f"  {label} n={mask.sum()} Q={interval(q)}")


def segment(c, basis, ix, k, x, dx):
    """Exact straight segment. Propagate affine pieces as in sline.pieces with two moving inputs."""
    line = np.arange(len(ix))
    lo, hi = np.zeros(len(ix)), np.ones(len(ix))
    h, v = np.zeros((2, len(ix), 16))
    gates = []
    for j in range(10):
        a = h @ c.net.wh.T + x[line, j, None] * c.net.wi
        b = v @ c.net.wh.T + dx[line, j, None] * c.net.wi
        roots = np.divide(-a, b, where=b!=0, out=np.full_like(a, np.inf))
        interior = (roots > lo[:, None]) & (roots < hi[:, None])
        bounds = np.column_stack((lo, np.sort(np.where(interior, roots, hi[:, None]), axis=1), hi))
        parent, col = np.nonzero(np.diff(bounds, axis=1) > 0)
        lo, hi = bounds[parent, col], bounds[parent, col+1]
        on = a[parent] + b[parent] * ((lo+hi)/2)[:, None] > 0
        h, v, line = a[parent]*on, b[parent]*on, line[parent]
        if j == k:
            velocity = v
        if j > k:
            velocity = velocity[parent]
            gates = [g[parent] for g in gates] + [on]
    grad = c.net.wo[c.a[ix[line]]] - c.net.wo[c.t[ix[line]]]
    for on in reversed(gates):
        grad = (grad*on) @ c.net.wh
    proj = ((velocity @ basis) * (grad @ basis)).sum(1)
    pieces = np.column_stack((velocity*grad, proj)) * (hi-lo)[:, None]
    starts = np.searchsorted(line, np.arange(len(ix)))
    return np.add.reduceat(pieces, starts, axis=0), len(line)


def input_path(c, basis, masks, path, observed):
    changes = np.zeros((len(c.i), 17))
    intervals = 0
    for sl, k in c.groups:
        for start in range(sl.start, sl.stop, 512):
            ix = c.i[start:min(start+512, sl.stop)]
            x = c.x[ix]
            dx = np.zeros_like(x)
            i = np.arange(len(ix))
            dx[i, c.a[ix]], dx[i, c.t[ix]] = c.g[ix], -c.g[ix]
            routes = [dx] if path=="direct" else [np.maximum(dx, 0), np.minimum(dx, 0)]
            if path == "low":
                routes.reverse()
            for move in routes:
                part, count = segment(c, basis, ix, k, x, move)
                changes[ix] += part
                intervals += count
                x = x + move
    total, p = changes[:, :16].sum(1), changes[:, 16]
    err = np.abs(total+c.md).max()
    assert err < 1e-8, err
    def share(x):
        return interval(estimate(-c.md*x, c.base))

    print(f"  natural_path {path} pieces={intervals} max_abs_closure={err:.2e} "
          f"message={share(p)} residual={share(total-p)} message_Q={interval(quality((c.md+p)**2,c.base))} "
          f"vs_patch_rel_RMSE={norm(observed-p)/norm(observed):.4f}")
    if path == "direct":
        print("  natural_path signed_share_per_unit", -c.md @ changes[:, :16] / c.base.sum())
        print("  natural_path controls", *(f"{key}={share(changes[:, :16] @ mask)}" for key, mask in masks.items()))


def diagnostics(c, basis, raw, controls, count, paths):
    patch = np.maximum(c.d + raw, 0) - c.d
    logits, flips = c.replay(c.d + patch, audit=True)
    primary = score(c, "primary", logits)
    size = norm(patch)
    print(f"  message clipped={((c.d+raw)<0).any(1).mean():.4f} "
          f"energy_vs_full={np.sum(size**2)/np.sum(c.delta**2):.4f} "
          f"lost_span_energy={np.sum((patch-(patch@basis)@basis.T)**2)/np.sum(size**2):.5f}")
    if ((c.d+raw)<0).any():
        score(c, "unclipped", c.replay(c.d + raw))
    contracted = c.delta * (size / norm(c.delta))[:, None]
    assert np.allclose(norm(contracted), size)
    assert (size <= norm(c.delta)+1e-10).all()
    score(c, "same_norm_donor", c.replay(c.d + contracted))
    for key, mask in controls.items():
        comp = score(c, key, c.replay(c.d + c.delta*mask))
        print(f"  primary minus {key} Q={interval(diff(primary, comp))}")
    rng = np.random.default_rng(SEEDS[3])
    for label, space in (("all", np.eye(16)), ("message", basis)):
        raw_q, legal = shams(c, space, size, count, rng, label)
        print(f"  primary minus {label} sham raw/reflected Q={interval(diff(primary, raw_q))} "
              f"{interval(diff(primary, legal))}")
    tangent(c, patch, flips, logits)
    for path in paths:
        input_path(c, basis, controls, path, c.margin(logits-c.ld))
    return primary


def evaluate(name, c, decoder, controls, count, paths):
    full(c)
    basis = np.linalg.qr(decoder)[0]
    projected = (c.delta @ basis) @ basis.T
    ideal = c.ideal @ np.linalg.pinv(decoder)
    if name == "example":
        score(c, "decoder", c.replay(np.maximum(c.d+projected, 0)))
        basis = np.eye(16)[:, C]
        raw = (c.delta @ basis) @ basis.T
        ideal = (c.ideal * np.abs(c.net.wi[C])) @ basis.T
        message = c.delta[:, C] / np.abs(c.net.wi[C])
    else:
        raw = projected
        message = c.delta @ decoder
    print(f"  R-D message slope_on_g={c.g @ message / (c.g @ c.g)} "
          f"ideal_RMSE={np.sqrt(((message-c.ideal)**2).mean(0))}")
    score(c, "symbolic", c.replay(np.maximum(c.d + ideal, 0)))
    return diagnostics(c, basis, raw, controls, count, paths)


def run(smoke):
    cal, dev, test, count = (256, 64, 128, 2) if smoke else (8192, 1024, 16384, 16)
    paths = ("direct", "low", "high")
    seeds = tuple(s-1000 for s in SEEDS[:3]) if smoke else SEEDS[:3]
    print(f"Python={sys.version.split()[0]} numpy={np.__version__} file={DATA} sha256={hashlib.sha256(DATA.read_bytes()).hexdigest()}")
    print({k:os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")})
    print(f"smoke={smoke} cal/dev/test={cal}/{dev}/{test} seeds={seeds} sham={count}x{SEEDS[3]}")
    print("R puts M,S at a,t. D interchanges. Blocked raises b<a to M+g. Patch after t+1. All paired rows retained.")
    print("Q=1-SSE(P-R)/SSE(D-R), m=l_a-l_t. Q10 centered vector. 95% paired delta CI by input, fixed models and calibration.")
    print("sign = D-R or D-P in predicted direction (a up, t down, m up on record, reversed on blocked).")
    print("restore = agrees with R on R!=D predictions. wrong_restore conditions also on R incorrect. R_task scores true R label.")
    print("Closer compares |P-R| vs |D-R| on m. Overshoot crosses R. Low gap g<=.15. Shams match clipped patch norm in RMS units.")
    print("Near-zero direction changes can be ties. Normal intervals for proportions are untruncated. All subgroup checks exploratory.")
    print("Controls selected on dev records only. Signed share=-sum(m_D-R*m_P-D)/sum(m_D-R^2). No independent-causality assumption.")
    print("Smoke fix: batched subset indexing raised ValueError; corrected before held-out data and checked against scalar enumeration.")
    print("Smoke midpoint path integration missed narrow regions. Exact affine pieces now checked against every endpoint.")
    print("Path vs_patch_rel_RMSE = norm(attributed change - patch change)/norm(patch change) on m.")
    print("Direct interpolates inputs. Low/high visit ties at S/M. Shares are decomposition along each path, not isolated rescues.")
    development = pairs(dev, seeds[1])
    models = {}
    for name in ("example", "s1"):
        net, decoder = calibrate(name, cal, seeds[0])
        controls = Swap(net, development, False).best_four(name)
        models[name] = net, decoder, controls
    held = pairs(test, seeds[2])
    for name, (net, decoder, controls) in models.items():
        print(f"\n{name} primary=" + ("coordinates 7,6,1,8" if name=="example" else "RMS decoder span + ReLU clipping"), flush=True)
        q = [evaluate(name, Swap(net, held, blocked), decoder, controls, count, paths) for blocked in (False, True)]
        print(f"{name} record minus blocked Q={interval(diff(*q))}", flush=True)
    print(f"CPU_seconds={time.process_time():.3f} wall_seconds={time.monotonic()-START:.3f} "
          f"max_RSS_KiB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}")


if __name__ == "__main__":
    run("--smoke" in sys.argv)
