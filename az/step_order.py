"""Training the two-input comparison with coupled batches and separate rate schedules."""

import numpy as np

from az import centers as c
from az import overlap as o
from az.native import F64, I32, INT, kernel


def rescaling(g):
    """Multipliers on the two input weights, four recurrent weights and two readout rows."""
    if g.shape[-1] != 2 or not (np.isfinite(g) & (g > 0)).all():
        raise ValueError("positive hidden gains required")
    return np.concatenate(
        [g, (g[..., None] / g[..., None, :]).reshape(*g.shape[:-1], 4), 1 / g, 1 / g], axis=-1
    )


def scale(s, g):
    """Covectors (gradients) and their squares transform inversely."""
    a = rescaling(g)
    return s * np.stack([a, 1 / a, 1 / a**2], axis=-2)


def spectrum(theta, v, eta):
    D = c.FREQUENCY / (np.sqrt(v) + 1.0e-8)
    J = c.jac(theta)[:, 4:]
    M = (J * D[:, None, :]) @ J.transpose(0, 2, 1)
    A, B, _, _ = c.coord(theta)
    return np.linalg.eigh(M * (c.H0 * (A + B) * eta)[:, None, None])


def predict(states, age, lr, stops, rule="full", block=256, window=2048):
    """Forecast weights, average angular loss and motion over the end of each interval."""
    opts = np.tile([1.0, 1.0, 1.0, 1.0, 1024.0, 0.0, 1.0], (len(states), 1))
    if not len(stops) or window <= 0 or np.min(np.diff([age, *stops])) < window:
        raise ValueError("expected separated measurement windows")
    taps = sorted({t - age - j for t in stops for j in (0, window) if t - j > age})
    ids = np.searchsorted(taps, np.asarray(stops) - age)
    f = c.forecast(states, age, opts, taps, rule, block, schedule=lr[: taps[-1]])
    theta = f.theta[:, ids].reshape(-1, 8)
    v = f.v[:, ids].reshape(-1, 8)
    d, U = spectrum(theta, v, np.tile(lr[np.array(stops) - age - 1], len(states)))
    z = f.covariance[:, ids].reshape(-1, 2, 2)
    e = f.offset[:, ids].reshape(-1, 2)
    r2 = (z.trace(axis1=1, axis2=2) + (e * e).sum(1)) / 2
    # Stationarity of each momentum mode fixes its lag-one displacement variance.
    dz = U.transpose(0, 2, 1) @ z @ U
    velocity = 2 * (dz.diagonal(axis1=1, axis2=2) * d * (0.1 / 1.9)).sum(1)
    err = f.error(1 - o.solve(states[:, 0])["first"])[:, ids]
    stats = np.c_[r2, velocity, d].reshape(len(states), len(ids), 4)
    return {"w": f.weights(states[:, 0])[:, ids], "small": stats, "error": err, "valid": f.valid}


def follow(start, age, schedule, stops, rng, window=2048):
    """Yield the final window and cumulative diagnostics at each absolute update count.

    schedule[t,j] is the rate in arm j on update age+t. All arms use the same inputs.
    Reuse rng to continue from a fork with a new set of arms.
    """
    s = np.array(start, dtype=float, order="C", copy=True)
    n = len(s)
    if age < 512 or s.shape != (n, 3, 10) or not n or window <= 0 or not len(stops):
        raise ValueError("expected mature states and a positive measurement window")
    lr = np.broadcast_to(schedule, (stops[-1] - age, n))
    if not np.isfinite(lr).all() or np.any(lr < 0):
        raise ValueError("rates must be finite and nonnegative")
    if np.min(np.diff([age, *stops])) < window:
        raise ValueError("measurement windows overlap")
    run = kernel(__file__, "step", (INT, INT, INT, F64, F64, F64, F64, I32, F64), *o.FLAGS)
    bad = np.zeros(n, np.int32)
    peak = np.zeros(n)
    buf = np.empty((1024, n, 3, 10))
    t = age
    for end in stops:
        y = np.empty((window + 1, n, 3, 10))
        first = end - window
        while t < end:
            if t == first:
                y[0] = s
            k = min(1024, end - t, first - t if first > t else end - t)
            run(
                t,
                k,
                n,
                rng.normal(size=(k, 2, 1024)),
                np.ascontiguousarray(lr[t - age : t - age + k], float),
                s,
                buf,
                bad,
                peak,
            )
            if t >= first:
                y[1 + t - first : 1 + t - first + k] = buf[:k]
            t += k
        if not np.isfinite(y).all():
            raise FloatingPointError("nonfinite path")
        yield end, y, bad.copy(), peak.copy()


def measure(y, age, lr, initial):
    """Exact sector probabilities and motion of the two comparison thresholds."""
    w = y[:, :, 0].copy()
    ok = o.oriented(w)
    w[~ok] = initial[0]
    z = o.solve(w.reshape(-1, 10))
    r = (z["cut"] - [1, -1]).reshape(*ok.shape, 2)
    r2 = (r[1:] ** 2).mean((0, 2))
    vel = (np.diff(r, axis=0) ** 2).sum(2).mean(0)
    err = 1.0 - z["first"].reshape(ok.shape)
    err[~ok] = 1.0
    last = y[-1].copy()
    last[~ok[-1]] = initial
    th, _, v = c.pack(last, age)
    d, _ = spectrum(th, v, lr)
    return {
        "state": last,
        "error": err[1:].mean(0),
        "small": np.c_[r2, vel, d],
        "tie": z["tie"].reshape(ok.shape).max(0),
    }
