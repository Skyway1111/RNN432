"""Continue all arms on common future batches, scoring at fixed and event-relative ages."""
from functools import cache

import numpy as np

from core import BATCH, DIM, N, STOP, TIMES, batch, network, seed, train, update
from events import ARMS, INJECT, SINGLE

PANEL = 4096
MEASURES = ('error', 'change', 'fix', 'harm', 'other', 'matchE', 'matchI', 'vsE', 'vsR',
            'matchEI', 'tie', 'bothWrongHit')


@cache
def panels(dev):
    a = 1978000 if dev else 1966000
    x = np.vstack([np.random.default_rng(a+k).standard_normal((PANEL, N)) for k in (100, 101)])
    return x, x.argsort(1, kind='stable')[:, -2]


def decide(w, i):
    # All choices, including FP32-trained weights, evaluated in FP64.
    x, _ = panels(i < 0)
    a, r, o = network(w.astype(float, copy=False))
    h = np.maximum(x[:, :1]*a, 0)
    for token in x[:, 1:].T:
        h = h @ r.T
        h += token[:, None]*a
        np.maximum(h, 0, out=h)
    scores = h @ o.T
    choice = scores.argmax(1)
    ties = np.count_nonzero(scores == scores[np.arange(len(x)), choice, None], axis=1) > 1
    return np.stack((choice, ties))


def decisions(i, path, n=0):
    # Shape of path (time, arm, weight). The first three arms are A, E, R.
    y = panels(i < 0)[1]
    result = []
    for models in path:
        choices = np.stack([decide(w, i) for w in models])
        c, ties = choices[:, 0], choices[:, 1].astype(bool)
        a, e, r = c[:3]
        iv = c[n]
        wrong, changed = c != y, c != a
        columns = (wrong, changed, changed & ~wrong, changed & (a == y),
                   changed & wrong & (a != y), changed & (c == e), changed & (c == iv),
                   c != e, c != r, (r != e) & (c == e) & (a == r), ties,
                   changed & wrong & (a != y) & (c == e))
        row = np.stack(columns, axis=1)
        result.append(row.reshape(len(models), len(columns), 2, PANEL).sum(3))
    return np.stack(result)


def first(ev, single):
    a, e = ev['before']
    ga, ge, gr = ev['grad']
    t = int(ev['t'])
    A, E = update(a, ga, t), update(e, ge, t)
    R = update(e, gr, t)
    arms = [A, E, R, R, *(update(a, ga+g, t) for g in ev['inj'])]
    if not single:
        arms.extend([A, update(e, gr+ev['inj'][1], t), R, arms[4],
                     update(a, ev['bit'], t), update(a, ga+ev['local'], t)])
    return np.stack(arms)


def follow(i, stream, bank, ev, single=False):
    t = int(ev['t'])
    if t > STOP:
        fixed = ev['before'][[0, 1, 1, 1], 0]
        return dict(fixed=fixed, fixed_choices=decisions(i, [fixed])[0])
    names = SINGLE if single else ARMS
    k = len(names)
    states = first(ev, single)
    assert len(states) == k
    dtype = np.float32 if single else np.float64
    assert states.dtype == dtype
    rng = np.random.default_rng(seed(i, 2+stream))
    for _ in range(t):
        rng.standard_normal((BATCH, N))
    s, H = bank['s'], bank['H']
    # From A on the event step. Measure realized response, including v.
    dw = (states[:, 0]-states[:1, 0]).astype(float)
    shock = np.column_stack([np.linalg.norm(dw/s, axis=1), np.linalg.norm(dw, axis=1),
                             np.sum((dw @ H)*dw, 1)])
    path = np.empty((STOP+1, k, DIM), dtype=dtype)
    path[0] = states[:, 0]
    count = np.zeros((STOP, k), dtype=np.int64)
    own = np.zeros_like(count)
    versus = np.zeros_like(count)
    token, _, receiver = ev['flips'][0]
    active = np.zeros((STOP, 2), bool)
    for h in range(1, STOP+1):
        x, y = batch(rng, dtype)
        states[0], ref = train(states[0], x, y, t+h)
        for m in range(1, k):
            a = names[m]
            masks = ref if a in 'FM' else None
            add = ev['j'] if h == 8 and a in 'DY' else None
            states[m], flag = train(states[m], x, y, t+h, masks, add)
            if m == 1:
                edited = flag
            versus[h-1, m] = np.count_nonzero(edited != flag)
            diff = ref != flag
            count[h-1, m] = np.count_nonzero(diff)
            own[h-1, m] = np.count_nonzero(diff[token, :, receiver])
        versus[h-1, 0] = count[h-1, 1]
        path[h] = states[:, 0]
        active[h-1] = np.any(states[1:3] != states[3], axis=(1, 2))
    fixed = path[STOP-t, :4]
    observed = path[TIMES]
    event_choices = decisions(i, observed, names.index('I'))
    fixed_choices = decisions(i, [fixed])[0]
    diff = (path-path[:, :1]).astype(float)/s
    energy = np.sum(diff*diff, axis=2)
    off = diff[:, 1:3]-diff[:, 3:4]
    leave = np.sum(off*off, 2) > 100.*energy[:, 3:4]
    at = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128])
    d = diff[at]*s
    he = ((d @ H)*d).sum(2)
    out = dict(fixed=fixed, fixed_choices=fixed_choices, event_choices=event_choices,
               observed=observed, count=count, own=own, versus=versus, shock=shock, active=active,
               energy=energy, leave=leave, he=he)
    if not single:
        forecast = observed[:2, :1]+ev['pred'].swapaxes(0, 1)
        models = np.concatenate((observed[:2, :5], forecast), axis=1)
        out['predicted'] = decisions(i, models, 4)[:, 5:]
        d = (observed[:2, 4]-observed[:2, 0])/s
        pred = ev['pred']/s
        out['fit'] = np.stack([np.sum((pred-d)**2, 2), np.sum(pred*d, 2),
                               np.sum(pred**2, 2)], axis=2)
        # Compare the same injection shifted by eight updates, both four and
        # sixteen updates after delivery, on each branch's contemporaneous A.
        focus = [names.index(a) for a in 'AERIDY']
        out['delay'] = decisions(i, path[[12, 24]][:, focus], 3)
        out['twelve'] = path[[12, 24]][:, focus]
    return out


# Eight fresh futures per realized event. Stop each arm after the second switch.
REPEATS = 8
ALT = 'ISHLhl'


def repeat(i, stream, ev):
    t = int(ev['t'])
    if t > STOP:
        return dict(t=t)
    index = [ARMS.index(a) for a in 'A'+ALT]
    initial = first(ev, False)[index]
    second = np.full((REPEATS, len(ALT)), 9, dtype=np.int64)
    for r in range(REPEATS):
        seed0 = (1967000+i+256*(r+REPEATS*stream) if i >= 0
                 else 1979000+(-i-1)*16+REPEATS*stream+r)
        rng = np.random.default_rng(seed0)
        states = initial.copy()
        for h in range(1, 9):
            x, y = batch(rng, np.float64)
            states[0], ref = train(states[0], x, y, t+h)
            for p in np.flatnonzero(second[r] == 9):
                states[p+1], f = train(states[p+1], x, y, t+h)
                if not np.array_equal(f, ref):
                    second[r, p] = h
    return dict(t=t, second=second)
