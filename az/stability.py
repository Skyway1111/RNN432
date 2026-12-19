"""Discrete Adam modes and oscillation energy for the two-boundary comparison."""

import numpy as np

from az import centers as c
from az import overlap, response
from az.native import F64, I32, INT, kernel


def limit(beta):
    """The fast root of the momentum update crosses -1 here."""
    return 2 * (1 + beta) / (1 - beta)


def field(th, den):
    """Slow drift after removing the virtual classifier noise from both moments."""
    a, b, _, ct = c.coord(th)
    g = c.rebuild(th, c=np.broadcast_to([1, -1], ct.shape))
    F, Q = c.flux(g)
    D = c.FREQUENCY / (np.sqrt(den) + 1e-8)
    G = c.jac(g)
    J = G[:, 4:].copy()
    M = (J * D[:, None, :]) @ J.transpose(0, 2, 1)
    L = np.linalg.solve(M, J * D[:, None, :]).transpose(0, 2, 1)
    step = D * (F[:, None, :] @ G)[:, 0] - 0.001 * th
    lam = J @ step[:, :, None]
    offset = np.linalg.solve(M, lam)[:, :, 0] / ((a + b) * c.H0)[:, None]
    step -= (L @ lam)[:, :, 0]
    G[:, 4:] = 0
    noise = ((Q - F[:, :, None] * F[:, None, :]) @ G * G).sum(1) / 1024
    vnext = noise + ((step + 0.001 * th) / D) ** 2
    return step, vnext, offset, J, L


def spectrum(theta, v, eta, scale):
    a, b, *_ = c.coord(theta)
    H = (a + b) * c.H0
    J = c.jac(theta)[:, 4:]
    D = c.FREQUENCY / (np.sqrt(v) + 1.0e-8)
    q, U = np.linalg.eigh((J * D[:, None, :]) @ J.transpose(0, 2, 1))
    q *= scale
    h = q.argmax(1)
    u = np.take_along_axis(U, h[:, None, None], axis=2)[..., 0]
    return q.max(1) * eta * H, u, h, D, J


def surface(theta, v, eta, persist, critical, allowed, scale):
    """Add the least gradient energy needed to hold the leading root at -1."""
    # Input is the provisional state without high-frequency action.
    a, b, *_ = c.coord(theta)
    H = (a + b) * c.H0
    J = c.jac(theta)[:, 4:]
    size = H * eta
    addition = np.zeros_like(v)
    z = np.zeros((len(v), 2, 2))
    for _ in range(7):
        var = v + addition
        val, u, h, d, _ = spectrum(theta, var, eta, scale)
        debt = np.maximum(val - critical, 0.0) * allowed
        if not np.any(debt > 1.0e-10):
            break
        p = ((u[:, None, :] @ J)[:, 0]) ** 2
        # Change v in the direction of per-parameter squared gradients in this mode.
        bstar = (1 - persist) * H**2
        dd = 0.5 * size * bstar * scale[np.arange(len(h)), h] * (p * p * d / var).sum(1)
        energy = debt / dd
        addition += (energy * bstar)[:, None] * p
        z += energy[:, None, None] * (u[:, :, None] * u[:, None, :])
    return v + addition, z


def evolve(start, opt, T, age, rule="full", block=16):
    """Forecast first crossing, the two fast directions and moments in the final 1,024 steps."""
    if block < 1 or T < 1024 or 1024 % block or T % block:
        raise ValueError("expected a block dividing the final 1,024 steps and the horizon")
    if rule not in {"full", "registered", "common", "nobend", "free", "static"}:
        raise ValueError("unknown propagation rule")
    beta = np.full(len(opt), 0.9) if rule == "common" else opt[:, 7]
    if rule == "common":
        rule = "registered"
    n = len(opt)
    theta, _, v = c.pack(start, age)
    fixed = v.copy()
    lr = response.rates(2, age, T + 1)
    e0 = lr[0] * opt[:, 6]
    scale = np.ones((n, 2))
    scale[opt[:, 8] == 1, 1] = 0.60
    scale[opt[:, 8] == 2, 0] = 0.60
    d0, U0, _, D0, J0 = spectrum(theta, v, e0, scale)
    threshold = limit(beta)
    times = np.where(d0 >= threshold, 0.0, float(T + 1))
    vec = U0.copy()
    weightvec = D0 * (U0[:, None, :] @ J0)[:, 0]
    zlast = np.zeros((n, 2, 2))
    dprev = d0
    t = 0
    curve = []
    while t < T:
        k = min(block, T - t)
        eta = opt[:, 6] * lr[t : t + k].mean()
        den = np.where(opt[:, 5:6] > 0, fixed, v)
        if rule == "static":
            step = V = np.zeros_like(theta)
            offset = np.zeros((n, 2))
        else:
            step, V, offset, J, L = field(theta, den)
        if rule in {"full", "registered"}:
            a, b, *_ = c.coord(theta)
            force, drag = c.curvature(theta, L, zlast, (a + b) * c.H0)
            corr = c.FREQUENCY / (np.sqrt(den) + 1e-8) * (force + drag)
            # The registered run projected the field before adding this correction.
            if rule == "full":
                corr -= (L @ (J @ corr[:, :, None]))[..., 0]
            step += corr
        vfac = 0.999**k * (1 - 0.999 ** (age + t)) / (1 - 0.999 ** (age + t + k))
        theta += k * eta[:, None] * step
        v = vfac * v + (1 - vfac) * V
        t += k
        end = opt[:, 6] * lr[t]
        d, u, _, D, J = spectrum(theta, np.where(opt[:, 5:6] > 0, fixed, v), end, scale)
        crossed = (d >= threshold) & (times > T)
        times[crossed] = t - k + k * (threshold[crossed] - dprev[crossed]) / (d[crossed] - dprev[crossed])
        vec[crossed] = u[crossed]
        weightvec[crossed] = (D * (u[:, None, :] @ J)[:, 0])[crossed]
        if rule not in ("free", "static") and ((d >= threshold) & (opt[:, 5] == 0)).any():
            v, zlast = surface(theta, v, end, vfac, threshold, opt[:, 5] == 0, scale)
        else:
            zlast = np.zeros_like(zlast)
        dprev = d
        if t > T - 1024:
            curve.append([zlast.copy(), offset])
    C = np.mean([y for y, z in curve], axis=0)
    R = C + np.mean([z[:, :, None] * z[:, None, :] for y, z in curve], axis=0)
    return times, vec, theta, R, weightvec


def modes(path, opt, age):
    steps, n = path.shape[:2]
    theta, _, v = c.pack(path.reshape(-1, 3, 10), age)
    v = v.reshape(steps, n, 8) * (1 - 0.999**age) / (1 - 0.999 ** np.arange(age, age + steps)[:, None, None])
    v = np.where((opt[None, :, 5:6] > 0), v[:1], v)
    a, b, _, cuts = c.coord(theta)
    J = c.jac(theta)[:, 4:]
    D = c.FREQUENCY / (np.sqrt(v.reshape(-1, 8)) + 1e-8)
    M = (J * D[:, None, :]) @ J.transpose(0, 2, 1)
    S = a + b
    eta = (response.rates(2, age, steps)[:, None] * opt[:, 6]).ravel()
    d, R = np.linalg.eigh(M * (S * c.H0 * eta)[:, None, None])
    R *= np.where(R[:, 0:1] < 0, -1, 1)
    f = cuts - [1, -1]

    def unflat(x):
        return x.reshape(steps, n, *x.shape[1:])

    return tuple(map(unflat, (d, R, f, S, D)))


def follow(start, opt, seed, T, age):
    """Suppress the virtual noise and optionally attenuate a proposed Adam step."""
    if age < 8192 or T < 1 or opt.shape != (len(opt), 9) or start.shape != (3, 10):
        raise ValueError("expected a mature state and an intervention for each arm")
    if (opt[:, 8] * (opt[:, 0] != 0)).any():
        raise ValueError("selective damping requires boundary derivatives")
    v, w = c.nodes(32)
    rule = np.r_[0.5 * v * v, 4 * np.pi * w * v]
    fn = kernel(__file__, "turn", (INT, INT, INT, F64, F64, F64, F64, F64, F64, I32), *overlap.FLAGS)
    n = len(opt)
    a = np.empty((T + 1, n, 3, 10))
    a[0] = start
    s = a[0].copy()
    opt = np.ascontiguousarray(opt, float)
    bad = np.zeros(n, np.int32)
    std = np.sqrt(s[:, 2] / (1 - 0.999**age))
    rng = np.random.default_rng(seed)
    for t in range(0, T, 128):
        m = min(T - t, 128)
        x = rng.normal(size=(m, 2, 1024))
        fn(t + age, m, n, x, s, opt, rule, std, a[t + 1 : t + m + 1], bad)
    assert np.isfinite(a).all()
    return a, bad
