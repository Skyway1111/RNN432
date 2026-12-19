"""Predict which weights retain or receive a displacement during ordinary AdamW training."""
import numpy as np

from az import field, response


def unit(x):
    size = np.linalg.norm(x)
    return x / size if size > 1e-9 else np.zeros_like(x)


def span(rows):
    _, s, v = np.linalg.svd(rows, full_matrices=False)
    basis = v[s > 1e-10 * max(1., s.max())]
    return basis.T @ basis


def symmetry(w, scale, d, n):
    """Project onto infinitesimal hidden-unit rescalings in the Adam metric."""
    eye = np.eye(d)
    relative = np.concatenate([eye, (eye[:, None] - eye[None, :]).reshape(-1, d), np.tile(-eye, (n, 1))])
    tangent = w[:, None] * relative
    return span((tangent / scale[:, None]).T) * scale[:, None] / scale


def transfer(h, scale, rates, age, steps):
    """Map initial weight differences to predicted differences at the specified updates."""
    values, basis = response.modes(h, scale)
    gains = response.propagate(np.clip(values, 0., 37. / rates.max()), rates, age, displacement=1.)
    return (scale[:, None]*basis*gains[np.asarray(steps), None]) @ (basis.T/scale)


def interventions(state, d, n, age, steps, x, rng):
    """Pick a random target, single edges and two opposed changes with matched direct effect."""
    w, _, v = state
    recurrent = d + np.arange(d*d)
    target = rng.choice(recurrent)
    h, uniform = response.curvature(field.unpack(w, d, n), x)
    scale = response.scale(v, age)
    if np.trace(uniform) > 0:
        uniform *= np.trace(h) / np.trace(uniform)
    scalar = np.sqrt((h.diagonal() @ scale**2) / max(np.trace(h), 1e-12))
    rates = response.rates(d, age, steps[-1])
    full = transfer(h, scale, rates, age, steps)
    flat = transfer(uniform, scale, rates, age, steps)
    common = transfer(h, np.full_like(scale, max(scalar, 1e-6)), rates, age, steps)
    sym = symmetry(w, scale, d, n)
    t = list(steps).index(256)
    a = full[t]
    e = np.eye(len(w))
    others = recurrent[recurrent != target]
    sender = others[abs(a[target, others]).argmax()]
    single = e[sender] * (1. if a[target, sender] >= 0 else -1.)
    retention = a.diagonal()[recurrent]
    high, low = recurrent[retention.argmax()], recurrent[retention.argmin()]

    # Remove direct, initial gradient, symmetry, uniform-class and scalar-Adam effects.
    rows = (e[target], h[target], sym[target], flat[t, target], common[t, target])
    excluded = np.stack([unit(y) for y in rows])
    p = e - span(excluded)
    delayed = unit(p @ (p @ a[target]))
    control = unit(p @ rng.normal(size=len(w)))
    if not delayed.any():
        delayed = unit(p @ rng.normal(size=len(w)))
    penalty = min(.2, abs(a[target] @ delayed)/(2*max(.2, a[target, target])))
    reverse, sham = [unit(v - penalty*e[target]) for v in (delayed, control)]
    edits = np.stack([e[target], e[high], e[low], single, delayed, control, reverse, sham])
    sites = np.array([target, high, low, target, target, target, target, target])
    assert np.max(abs(edits[4:6] @ excluded.T)) < 1e-8
    prediction = edits @ full.swapaxes(-1, -2)
    return sites, edits, prediction
