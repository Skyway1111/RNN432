"""Forecast learning along the two decision boundaries of the smallest comparison model."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.special import erf, expit, ndtr, roots_genlaguerre

from az import overlap, response
from az.native import F64, I32, INT, kernel

H0 = 1 / (8 * np.sqrt(np.pi))
EYE = np.eye(2)
# A unit change in readout contrast changes both logits in opposite directions.
FREQUENCY = np.array([1, 1, 2, 2, 1, 1, 1, 1])


def pack(states, age):
    """Sort by input sign. Replace two readout rows by their signed contrast."""
    w = states[:, 0]
    p = (w[:, 0] < 0).astype(int)
    order = np.column_stack([p, 1 - p])
    i = np.arange(len(w))[:, None]
    r = (order[:, :, None] * 2 + order[:, None, :]).reshape(len(w), 4) + 2
    rr = np.column_stack([order, order + 8, r])
    theta = w[i, rr].copy()
    theta[:, 2:4] -= w[i, order + 6]
    orient = np.array([1, -1, -1, 1, 1, 1, 1, 1])
    theta *= orient
    m = states[:, 1][i, rr] * orient
    v = states[:, 2][i, rr] / (1 - 0.999**age)
    if np.any(theta[:, :4] <= 0):
        raise ValueError("requires opposite signs and positively oriented slopes")
    return theta, m, v


def coord(theta):
    """Positive slopes A, B and two columns of λ and c in sign order."""
    a, b, p, q = theta[:, :4].T
    A = a * p
    B = b * q
    S = A + B
    u = theta[:, :2]
    d = theta[:, 2:4]
    R = theta[:, 4:].reshape(-1, 2, 2)
    g = R * u[:, None, :] * d[:, :, None]
    c = (g[:, 1] - g[:, 0]) / S[:, None]
    l = g[:, 0] + A[:, None] * c
    return A, B, l, c


def rebuild(theta, A=None, B=None, l=None, c=None):
    a, b, m, h = coord(theta)
    A = a if A is None else A
    B = b if B is None else B
    l = m if l is None else l
    c = h if c is None else c
    z = theta.copy()
    z[:, 2:4] = np.column_stack([A, B]) / z[:, :2]
    r = np.stack((l - A[:, None] * c, l + B[:, None] * c), 1)
    z[:, 4:] = (r / (z[:, None, :2] * z[:, 2:4, None])).reshape(len(z), 4)
    return z


def jac(theta):
    """Jacobian of (A, B, λ+, λ−, c+, c−) with respect to the eight parameters."""
    a, b, p, q = theta[:, :4].T
    A, B, _, c = coord(theta)
    shape = len(a), 6, 8
    J = np.zeros(shape)
    J[:, 0, 0] = p
    J[:, 0, 2] = a
    J[:, 1, 1] = q
    J[:, 1, 3] = b
    for j in range(2):
        u = theta[:, j]
        r = theta[:, 4 + j]
        s = theta[:, 6 + j]
        P = J[:, 2 + j]
        Q = J[:, 4 + j]
        P[:, j] = r * p
        P[:, 2] = u * r
        P[:, 4 + j] = u * p
        Q[:, j] = s * q
        Q[:, 3] = u * s
        Q[:, 6 + j] = u * q
        Q -= P + c[:, j, None] * (J[:, 0] + J[:, 1])
        Q /= (A + B)[:, None]
        P += A[:, None] * Q + c[:, j, None] * J[:, 0]
    return J


@cache
def nodes(n):
    x, w = overlap.rule(n)
    # Smooth at the origin. A quadratic map resolves the narrow-boundary layer.
    u = 0.5 * (x + 1)
    v = 48 * u * u
    return v, 48 * w * u * expit(-v) / (2 * np.pi)


def flux(theta, n=24):
    """Gradient at perfect classification, integrating both first signs analytically in |x|."""
    a, b, l, _ = coord(theta)
    if np.min(l) < -1.0e-7:
        raise ValueError(("negative overlap", np.min(l)))
    m = len(a)
    v, f = nodes(n)
    h = f * expit(-v)
    grad = np.zeros((m, 6))
    V = np.zeros((m, 6, 6))
    S = (a + b)[:, None]
    for i, sign in enumerate([1, -1]):
        lam = l[:, i, None].clip(min=1.0e-12)
        for side, (aa, bb) in enumerate(((a, b), (b, a))):
            k = 1.0 - 2 * side
            A = aa[:, None]
            B = bb[:, None]
            H = B * v / (S * lam)
            c0 = sign - k * lam / A
            P = 1 + c0 * c0
            Q = c0 * k * v / A
            R = (v / A) ** 2
            e0 = np.exp(-0.5 * R)
            eH = np.exp(-0.5 * (P * H**2 + 2 * H * Q + R))
            I = (
                np.sqrt(2 * np.pi / P)
                * np.exp(-0.5 * R / P)
                * (ndtr((P * H + Q) / np.sqrt(P)) - ndtr(Q / np.sqrt(P)))
            )
            J = (e0 - eH - Q * I) / P
            L = (v * I - lam * J) / A
            # The central piece, where both gates are on, has logit slope S.
            y = v / S
            U = np.sqrt(np.pi) * np.exp(-0.25 * y * y) * ndtr(-(2 * H + sign * k * y) / np.sqrt(2))
            e = np.exp(-(H**2) - sign * k * y * H - y * y / 2)
            Z = 0.5 * (e - sign * k * y * U)
            grad[:, :2] += ((y * U / S) @ f)[:, None]
            grad[:, side] += (L / A) @ f
            grad[:, 2 + i] += (J / A) @ f
            grad[:, 4 + i] -= k * (Z + J) @ f
            K = (I - H * eH - Q * J) / P
            M = (U + H * e - sign * k * y * Z) / 2
            for mode in [0, 1]:
                x = np.zeros((m, 6))
                w = np.zeros_like(x)
                if mode == 1:
                    x[:, :2] = 1.0
                    w[:, 4 + i] = -k * S[:, 0]
                    g0 = y * y * U / S
                    g1 = y * Z / S
                    g2 = M / S
                else:
                    x[:, side] = 1.0
                    w[:, 4 + i] = -k * A[:, 0]
                    w[:, 2 + i] = 1.0
                    g2 = K / A
                    g1 = (v * J - lam * K) / A**2
                    g0 = (v * v * I - 2.0 * v * lam * J + lam**2 * K) / A**3
                for xx, yy, coef in ((x, x, g0), (x, w, g1), (w, x, g1), (w, w, g2)):
                    V += xx[:, :, None] * yy[:, None, :] * (coef @ h)[:, None, None]
    return grad, V


def width(theta):
    a, b, l, _ = coord(theta)
    return l * (1 / a + 1 / b)[:, None]


def expand(s, theta, decay=1.0):
    """Restore native order. The readout common mode changes only through weight decay."""
    left = theta.shape[:-1]
    v = np.broadcast_to(s, (*left, 10))
    u = v.reshape(-1, 10)
    raw = theta.reshape(-1, 8)
    idx = np.arange(len(u))[:, None]
    j = (u[:, 0] < 0).astype(int)
    order = np.c_[j, 1 - j]
    rr = (order[:, :, None] * 2 + order[:, None]).reshape(-1, 4)
    w = u.copy()
    w[idx, order] = raw[:, :2] * [1.0, -1.0]
    w[idx, 2 + rr] = raw[:, 4:]
    ctr = 0.5 * (w[:, 6:8] + w[:, 8:]) * np.broadcast_to(decay, left).reshape(-1, 1)
    d = raw[:, 2:4] * [-0.5, 0.5]
    w[idx, order + 8] = ctr[idx, order] + d
    w[idx, order + 6] = ctr[idx, order] - d
    return w.reshape(*left, 10)


@cache
def table():
    """Average 2 log cosh over u² ~ Gamma(3/2,1) and a standard normal center error."""
    x, w = roots_genlaguerre(12, 0.5)
    y, t = roots_genlaguerre(24, -0.5)
    scale = np.sqrt(2 * np.outer(x, y)).ravel()
    wt = np.outer(w, t).ravel() * (2 / np.pi)
    z = np.geomspace(1.0e-5, 100.0, 4096)
    val = 2 * (np.logaddexp(z[:, None] * scale / 2, -z[:, None] * scale / 2) - np.log(2)) @ wt
    return np.r_[0, z], np.r_[0, val]


def multiplier(z):
    return np.interp(z, *table())


def stationary(H, N, T, U, C, rho, reps=14):
    """Solve the discrete covariance equation, then correct its two innovation variances."""
    A = T[:, :, None, :, None] * T[:, None, :, None, :]
    # Transfer basis for the two diagonal innovations and a general 2x2 input.
    n = len(T)
    loss = U @ C @ U.transpose(0, 2, 1)
    terms = U[:, :, None, :] * U[:, None, :, :]
    B = np.concatenate([loss[:, :, :, None], terms], -1)
    R = np.linalg.solve(np.eye(16) - A.reshape(n, 16, 16), B.reshape(n, 16, 3))
    b = R.reshape(n, 4, 4, 3)[:, :2, :2]
    e = b[..., 0].copy()
    for _ in range(reps):
        w = e.diagonal(axis1=1, axis2=2).clip(0.0)
        d = np.maximum(0.0, H[:, None] * multiplier(N[:, None] * np.sqrt(w)) - H[:, None] ** 2 * w) / 1024
        e = b[..., 0] + (b[..., 1:] @ (rho * d)[:, None, :, None])[..., 0]
    return e, d, b[..., 0]


def covariance(theta, J, F, Q, D, eta, opts, feedback=True):
    a, b, _, _ = coord(theta)
    H = (a + b) * H0
    N = J[:, 4:]
    R = N * D[:, None, :]
    M = R @ N.transpose(0, 2, 1)
    L = np.linalg.solve(M, R).transpose(0, 2, 1)
    rho = 1024.0 / opts[:, 4]
    m, v = opts[:, :2], opts[:, 2:4]
    cov = (Q - F[:, :, None] * F[:, None, :]) * (rho / 1024)[:, None, None]
    Eff = L.transpose(0, 2, 1) @ J.transpose(0, 2, 1)
    Eff[:, :, 4:] *= m[:, None, :]
    C = Eff @ cov @ Eff.transpose(0, 2, 1)
    Jv = J.copy()
    Jv[:, 4:] *= v[:, :, None]
    V = (Jv * (cov @ Jv)).sum(1)
    T = np.zeros((len(H), 4, 4))
    T[:, 2:, :2] = -0.1 * H[:, None, None] * EYE
    T[:, 2:, 2:] = 0.9 * EYE
    K = M * eta[:, None, None]
    T[:, :2] = K @ T[:, 2:]
    T[:, :2, :2] += EYE
    U = np.concatenate([K, EYE + np.zeros_like(M)], axis=1) * 0.1
    E, inc, E0 = stationary(H, a + b, T, U, C, rho[:, None] * m * m)
    if feedback:
        V += np.sum(N * N * (inc * rho[:, None] * v * v)[:, :, None], 1)
    else:
        E = E0
    return L, E, V


def curvature(theta, L, E, h):
    a, b, p, q = theta[:, :4].T
    S = a * p + b * q
    K = L @ E
    # c = (R_n q − R_p p)*a_sender/(ap+bq), so D² c[v] from quotient rule.
    z = theta[:, 4:].reshape(-1, 2, 2)
    J = jac(theta)
    N = J[:, 4:]
    G = J[:, :2].sum(1)
    C = coord(theta)[3]
    warp = np.zeros_like(theta)
    for j in range(2):
        v = K[:, :, j]
        u = theta[:, j]
        dp, dq = v[:, 2], v[:, 3]
        x, y = z[:, :, j].T
        dx, dy = v[:, 4 + j], v[:, 6 + j]
        r = dy * q + y * dq - dx * p - x * dp
        hess = np.zeros_like(theta)
        hess[:, j] = r
        hess[:, 2] = -x * v[:, j] - dx * u
        hess[:, 3] = y * v[:, j] + dy * u
        hess[:, 4 + j] = -p * v[:, j] - dp * u
        hess[:, 6 + j] = q * v[:, j] + dq * u
        hess[:, :4] -= C[:, j, None] * v[:, [2, 3, 0, 1]]
        hess -= G * np.sum(N[:, j] * v, 1)[:, None] + N[:, j] * np.sum(G * v, 1)[:, None]
        warp += hess / S[:, None]
    drag = -0.5 * H0 * np.trace(E, axis1=1, axis2=2)[:, None] * G
    return -h[:, None] * warp, drag


def field(theta, v, eta, opts, scheme="full"):
    """Project out the restoring force on c. Keep the drift due to its fluctuations."""
    a, b, _, c = coord(theta)
    h = (a + b) * H0
    z = rebuild(theta, c=np.broadcast_to([1.0, -1.0], c.shape))
    J = jac(z)
    N = J[:, 4:]
    F, Q = flux(z)
    D = FREQUENCY / (np.sqrt(v) + 1.0e-8)
    L, E, V = covariance(z, J, F, Q, D, eta, opts, scheme != "linear")
    raw = np.sum(F[:, :, None] * J, 1)
    drift = raw
    if scheme in ["full", "linear"]:
        f, drag = curvature(z, L, E, h)
        drift = drift + f + drag
    rawstep = D * drift - 0.001 * theta
    lambda0 = (N @ rawstep[:, :, None])[..., 0]
    mean = (np.linalg.solve((N * D[:, None, :]) @ N.transpose(0, 2, 1), lambda0[:, :, None]))[..., 0] / h[:, None]
    step = rawstep - (L @ lambda0[:, :, None])[..., 0]
    g = (step + 0.001 * theta) / D
    extra = (N * (E @ N)).sum(1) * h[:, None] ** 2
    vtarget = V + g * g + extra
    return step, vtarget, E, mean, L, N


def _advance(theta, v, age, opts, taps, block, scheme, start, ok, lr):
    out = []
    stats = []
    ec = []
    mu = []
    t = 0
    eta = lr[0] * opts[:, 6]
    frozen = v.copy()
    Vsum = 0.0
    msum = 0.0
    zlast = 0
    _, _, _, mean, L, N = field(theta, v, eta, opts, scheme)
    c = coord(theta)[3]
    normal = (L @ (mean + np.array([1.0, -1.0]) - c)[:, :, None])[..., 0]
    m = start * FREQUENCY / (np.sqrt(v) + 1.0e-8)
    tangent = -9 * eta[:, None] * (m - (L @ (N @ m[:, :, None]))[..., 0])
    # Do not insert a negative-width transient at a reset.
    theta1 = theta + normal + tangent
    theta = np.where((coord(theta1)[2].min(1) > 0.0)[:, None], theta1, theta)
    while t < max(taps):
        z = min(block, min(i - t for i in taps if i > t))
        if t < 32:
            z = min(z, max(1, t // 4))
        eta = lr[t : t + z].mean() * opts[:, 6]
        used = np.where(opts[:, 5:6] > 0.0, frozen, v)
        step, vnext, E, mean, _, _ = field(theta, used, eta, opts, scheme)
        proposal = theta + (eta * z)[:, None] * step
        broken = (E.diagonal(axis1=1, axis2=2) < 0).any(1)
        broken |= (proposal[:, :4] <= 0).any(1) | (coord(proposal)[2] < -1.0e-7).any(1)
        ok &= ~broken
        theta = np.where(ok[:, None], proposal, theta)
        vnext = np.where(ok[:, None], vnext, v)
        rate = 0.999**z * (1 - 0.999 ** (t + age)) / (1 - 0.999 ** (t + age + z))
        v = v * rate + vnext * (1 - rate)
        Vsum = Vsum + z * E
        msum = msum + z * mean
        t += z
        if t in taps:
            out.append(theta)
            stats.append(v)
            ec.append(Vsum / (t - zlast))
            mu.append(msum / (t - zlast))
            zlast = t
            Vsum = 0.0
            msum = 0.0
    return [np.stack(a, 1) for a in (out, stats, ec, mu)]


@dataclass
class Forecast:
    theta: np.ndarray
    v: np.ndarray
    covariance: np.ndarray
    offset: np.ndarray
    stiffness: np.ndarray
    valid: np.ndarray
    decay: np.ndarray

    def weights(self, initial):
        out = expand(initial[:, None], self.theta, self.decay)
        return np.where(self.valid[:, None, None], out, initial[:, None])

    def error(self, initial):
        """First-order angular risk for a Gaussian displacement of the two centers."""
        var = self.covariance.diagonal(axis1=-2, axis2=-1)
        sd = np.sqrt(np.maximum(var, 1.0e-30))
        a = self.offset
        err = (sd * np.sqrt(2 / np.pi) * np.exp(-0.5 * (a / sd) ** 2) + a * erf(a / (np.sqrt(2) * sd))).sum(-1) / (
            4 * np.pi
        )
        return np.where(self.valid[:, None], err, initial[:, None])


def forecast(states, age, opts, taps, scheme="full", block=48, *, schedule=None):
    """One trajectory per state. Unstable forecasts revert to the cut.

    Each row of opts holds the two multipliers for m, two for v, batch size,
    whether to freeze the denominator, and the learning rate multiplier.
    The optional schedule gives the base rate for each future step.
    """
    if scheme not in ("full", "linear", "nobend", "frozen") or block <= 0:
        raise ValueError("invalid scheme or block size")
    if opts.shape != (len(states), 7) or not len(taps) or any(a >= b for a, b in zip([0, *taps], taps)):
        raise ValueError("expected one policy per state and increasing positive horizons")
    lr = response.rates(2, age, max(taps)) if schedule is None else np.asarray(schedule)
    if lr.shape != (max(taps),) or not np.isfinite(lr).all() or np.any(lr < 0):
        raise ValueError("expected one finite nonnegative rate per future step")
    t, m, v = pack(states, age)
    opt = opts.copy()
    if scheme == "frozen":
        opt[:, 5] = 1.0
    a, b, _, c = coord(t)
    J = jac(t)[:, 4:]
    Q = J * (FREQUENCY / (np.sqrt(v[:, None, :]) + 1.0e-8))
    eig = (
        (a + b)
        * H0
        * lr[0]
        * opt[:, -1]
        * np.linalg.eigvalsh(Q @ J.transpose(0, 2, 1))[:, -1]
    )
    # For β₁=0.9, stability requires η H λmax(J D Jᵀ) < 2(1+β₁)/(1−β₁).
    unsteady = eig >= 38.0
    n = len(t)
    out = [
        np.broadcast_to(x[:, None], (len(x), len(taps), *x.shape[1:])).copy()
        for x in (t, v, np.zeros((n, 2, 2)), c - [1.0, -1.0])
    ]
    valid = ~unsteady

    def subset(ix):
        if not len(ix):
            return
        try:
            with np.errstate(invalid="raise", over="raise", divide="raise"):
                keep = np.ones(len(ix), bool)
                z = _advance(
                    t[ix],
                    v[ix],
                    age,
                    opt[ix],
                    taps,
                    block,
                    scheme="full" if scheme == "frozen" else scheme,
                    start=m[ix],
                    ok=keep,
                    lr=lr,
                )
            th = z[0].reshape(-1, 8)
            if (th[:, :4] <= 0).any() or (coord(th)[2] < -1.0e-7).any() or any(not np.isfinite(x).all() for x in z):
                raise ValueError("unstable shape")
            valid[ix[~keep]] = False
            for x, y in zip(out, z):
                x[ix[keep]] = y[keep]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            if len(ix) == 1:
                valid[ix] = False
            else:
                left, right = np.array_split(ix, 2)
                subset(left)
                subset(right)

    subset(np.flatnonzero(valid))
    scales, ix = np.unique(opt[:, 6], return_inverse=True)
    decay = np.stack([np.cumprod(1 - 0.001 * (lr * a))[np.asarray(taps) - 1] for a in scales])
    return Forecast(*out, eig, valid, decay[ix])


def train(states, opts, age, seed, taps):
    """Yield each interval of weights, the final (w,m,v) and cumulative disabled-step counts."""
    n = len(opts)
    if (
        states.shape != (n, 3, 10)
        or opts.shape != (n, 7)
        or age <= 0
        or not set(opts[:, 4]).issubset({256, 1024, 4096})
    ):
        raise ValueError("check state, batch size, and intervention dimensions")
    if not (opts[opts[:, 4] != 1024, :4] == 1.0).all():
        raise ValueError("noise correction requires batch 1024")
    v, w = nodes(32)
    rule = np.r_[0.5 * v * v, 4 * np.pi * w * v]
    state = states.copy(order="C")
    opt = np.ascontiguousarray(opts, float)
    initial = np.sqrt(state[:, 2] / (1.0 - 0.999**age))
    packs = 4 if (opt[:, 4] == 4096).any() else 1
    rng = np.random.default_rng(seed)
    f = kernel(__file__, "run", (INT, INT, INT, INT, F64, F64, F64, F64, F64, F64, I32), *overlap.FLAGS)
    bad = np.zeros(n, np.int32)
    t = 0
    for end in taps:
        if t >= end:
            raise ValueError("expected increasing stops")
        y = np.empty((end - t, n, 10))
        start = t
        while t < end:
            k = min(256, end - t)
            x = rng.normal(size=(k, packs, 2, 1024))
            f(age + t, k, n, packs, x, state, opt, rule, initial, y[t - start : t - start + k], bad)
            t += k
        if not np.isfinite(y).all():
            raise FloatingPointError("nonfinite path")
        yield y, state.copy(), bad.copy()
