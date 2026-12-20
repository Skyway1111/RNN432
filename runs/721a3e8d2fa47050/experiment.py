"""One CE-matched release. Forecast with independent data, then intervene at fixed g2."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, process_time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / '.cache'))
from common import AGES, CACHE, FIRST, HOME, R, load, rate, store, stream
from design import adam, basis, center_step, forecast, gradient, labels, loss, match, project, unit
from hardscore import KEYS, PAIR, scores

N = 160
C = np.arange(5) / 4
PRIOR_ROWS = 8192
TEST_ROWS = 8192
TRANSFER_ROWS = 4096
VALIDATION = 4096
BATCH = 16384
TAPS = (3, 4, 8, 32)
CELLS = ('ordinary', 'weights', 'moment', 'both')
BASE = ('release', 'first', 'c0', 'c25', 'c50', 'c75', 'ordinary')
MEMORY = ('all_m', 'all_v', 'R_v', 'outside_m')
SHAMS = ('proxy', 'direction', 'length', 'shuffled')
SUPPLEMENT = ('proxy0', 'proxy25', 'proxy50', 'proxy75')
DOSES = slice(2, 7)

def draw(i, t, j, *shape):
    return stream(i, t, j).standard_normal((*shape, 10), dtype=np.float32).astype(float)

def prepare(i, t, s):
    # Same GA design as #2534. The first actual batch is observable at release.
    plan = forecast(i, t, s, 0)
    x = draw(i, t, 3, 1024)
    y = labels(x)
    g = gradient(s[0], x, y)
    after = np.stack(adam(s, g, t))
    d = after[0] - s[0]
    center, r = center_step(d, g)
    center += s[0]
    center[:16], center[272:] = after[0, :16], after[0, 272:]
    q = basis(g[R], d[R], gradient(center, x, y)[R])
    a, b = project(plan['scores'][:2], q)
    w, align = match(center, r, unit(a - b), q[:, 2], x, y)
    loss0 = np.array([loss(m, x, y) for m in w])
    edit = w - after[0]
    resid = np.array([abs(norm(w - s[0]) - norm(d)).max(), np.ptp(norm(edit)),
                      abs(edit @ g).max(), np.ptp(loss0)])
    assert resid.max() < 1.e-9, resid
    assert np.all(edit[:, :16] == 0) and np.all(edit[:, 272:] == 0)
    return dict(after=after, w=w, loss0=loss0, align=align, resid=resid, soft=plan['pred'][0])

def release(data):
    state = np.stack([data['after']] * 2)
    state[:, 0] = data['w']
    return state

def grads(states, x):
    y = labels(x)
    w = states[..., 0, :]
    return np.stack([gradient(z, x, y) for z in w.reshape(-1, 432)]).reshape(w.shape)

def advance(s, g, t):
    return np.stack(adam(np.moveaxis(s, -2, 0), g, t), axis=-2)

def norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)

def metric(v, d):
    return (v * v * d).sum(-1)

def project_on(w, w0, d=1.):
    a = w0[0] - w0[1]
    return (w[..., 0, :] - w[..., 1, :]) @ (d * a) / metric(a, d)

def response(s, t, seq):
    one = advance(s, grads(s, seq[0]), t + 1)
    g2 = grads(one, seq[1])
    two = advance(one, g2, t + 2)
    # K is the displacement from c=1 to c=0 in each arm.
    den = np.sqrt(two[:, 2] / (1 - .999**(t+3))) + 1.e-8
    k = np.zeros_like(den)
    m = one[:, 1, R]
    k[:, R] = rate(t+2) * .9 * (m - m.mean(0)) / ((1 - .9**(t+3)) * den[:, R])
    u = one[:, 0, R] - (1 - .001 * rate(t+1)) * s[:, 0, R]
    cheap = np.zeros_like(k)
    cheap[:, R] = -.9 * (u - u.mean(0))
    return one, two, g2, k, cheap

def measure(weights, s, t, x):
    # Input order: [contrast, sign, weight]. Shared histories on every contrast.
    w = np.asarray(weights)
    y, switches = scores(w.reshape(-1, 432), x)
    d = np.sqrt(s[0, 2] / (1 - .999**(t+1))) + 1.e-8
    return dict(level=y.reshape(len(w), 2, -1), switches=switches,
                proj=project_on(w, s[:, 0]), metric=project_on(w, s[:, 0], d))

def estimate(i, t, s, rows):
    seq = draw(i, t, 4, 2, BATCH)
    one, two, _, k, cheap = response(s, t, seq)
    exact = two[:, 0] + (1-C[:, None, None]) * k
    proxy = two[:, 0] + (1-C[:-1, None, None]) * cheap
    x = stream(i, t, 5).standard_normal((rows, 9))
    raw = measure([s[:, 0], one[:, 0], *exact, *proxy], s, t, x)
    # Self-adjoint frozen preconditioning predicts D-projection from +1 alone.
    d = np.sqrt(s[0, 2] / (1 - .999**(t+1))) + 1.e-8
    y = metric(one[0, 0]-one[1, 0], d) / metric(s[0, 0]-s[1, 0], d)
    raw['symmetric'] = y + .9 * C * (raw['metric'][1]-1)
    return raw

def intervene(one, g2, t, full):
    # Copy all weights without change. One actual g2 per arm, shared across c.
    st = np.repeat(one[None], len(C) + len(MEMORY) * full, axis=0)
    mean = one.mean(0)
    st[:4, :, 1, R] = mean[1, R] + C[:4, None, None] * (one[:, 1, R]-mean[1, R])
    if full:
        st[5, :, 1] = mean[1]
        st[6, :, 2] = mean[2]
        st[7, :, 2, R] = mean[2, R]
        st[8, :, 1] = mean[1]
        st[8, :, 1, R] = one[:, 1, R]
    assert (st[:, :, 0] == one[:, 0]).all()
    return advance(st, g2, t+2)

def controls(i, t, one, two, target, cheap):
    w = one[:, 0]
    p, u = two[:, 0, R] - w[:, R], target[:, 0, R] - w[:, R]
    ratio = norm(u) / norm(p)
    axis = p / norm(p)
    fixed = (u*axis).sum(1, keepdims=True) * axis
    perm = stream(i, t, 8).permutation(256)
    raw = (u - p)[:, perm]
    orth = raw - (raw*axis).sum(1, keepdims=True) * axis
    shuffled = fixed + norm(u-fixed) * orth / norm(orth)
    steps = np.stack((u/ratio, p*ratio, shuffled))
    ctrl = np.repeat(two[None, :, 0], 3, axis=0)
    ctrl[:, :, R] = w[:, R] + steps
    err = np.array([abs(norm(steps[0]) - norm(p)).max(),
                    abs(norm(steps[1:]) - norm(u)).max(),
                    abs(norm(shuffled-p) - norm(u-p)).max(),
                    abs((shuffled*p).sum(1) - (u*p).sum(1)).max()])
    assert err.max() < 1.e-11, err
    return [two[:, 0] + cheap, *ctrl], dict(control_error=err, length=ratio.ravel())

def follow(t, seq, native, edit):
    # Cross W and m at +2. Direct weights retain native memory, and vice versa.
    states = np.stack([native, native, edit, edit])
    states[1, :, 0] = edit[:, 0]
    states[2, :, 0] = native[:, 0]
    assert (states[:, :, 2] == native[:, 2]).all()
    out = []
    for j, x in enumerate(seq[2:], 3):
        g = grads(states, x)
        if j == 3:
            assert (g[0] == g[2]).all() and (g[1] == g[3]).all()
        states = advance(states, g, t+j)
        if j in TAPS:
            out.extend(states[:, :, 0])
    return out

def native_path(after, seq, t, panel):
    state = after
    weights = [state[0]]
    for j, x in enumerate(seq, 1):
        state = advance(state, grads(state, x), t+j)
        if j in (1,2,*TAPS):
            weights.append(state[0])
    return scores(np.stack(weights), panel)[0]

def live(i, t, s, name, native=None):
    full = name == 'main'
    sibling = name == 'repeat'
    rows = TEST_ROWS if full else TRANSFER_ROWS
    seq = draw(i, t, 11 if sibling else 6, TAPS[-1] if full else 2, 1024)
    one, two, g2, k, cheap = response(s, t, seq)
    doses = intervene(one, g2, t, full)
    err = abs(doses[:5, :, 0] - (two[:, 0] + (1-C[:, None, None])*k)).max()
    assert err < 1.e-11, err
    np.testing.assert_array_equal(doses[4], two)
    weights = [s[:, 0], one[:, 0], *doses[:, :, 0]]
    details = dict(affine=err, proxy_error=np.linalg.norm(k-cheap)/np.linalg.norm(k))
    if full:
        extra, checks = controls(i, t, one, two, doses[0], cheap)
        weights.extend(extra)
        weights.extend(follow(t, seq, two, doses[0]))
        val = stream(i, t, 9).standard_normal((VALIDATION, 10))
        y = labels(val)
        ce = np.array([[loss(w, val, y) for w in pair] for pair in weights[:len(BASE)]])
        details.update(**checks, ce=ce, first=one[:, 0], endpoints=doses[[0, 4], :, 0])
    panel = stream(i, t, 12 if sibling else 7).standard_normal((rows, 9))
    if full:
        details['native'] = native_path(native, seq, t, panel)
    return dict(**measure(weights, s, t, panel), **details)

def names_for(stage, name):
    if stage == 'prior':
        return BASE + SUPPLEMENT
    if name != 'main':
        return BASE
    return BASE + MEMORY + SHAMS + tuple(f'{j}_{c}' for j in TAPS for c in CELLS)

def prior(i, t, s):
    data = prepare(i, t, s)
    return dict(**data, **estimate(i, t, release(data), PRIOR_ROWS if t == 32768 else TRANSFER_ROWS))

def row(d, i):
    return {k:d[k][i] for k in ('w','after')}

def experiment(stage, name, count=N):
    assert stage in ('prior', 'live') and name in ('main', 'earlier', 'repeat')
    assert name != 'repeat' or stage == 'live'
    t = 16384 if name == 'earlier' else 32768
    ids = FIRST + np.arange(N)
    if stage == 'prior':
        d = load(HOME/'starts.npz')
        np.testing.assert_array_equal(d['ages'], AGES)
        def run(i):
            return prior(i, t, d['states'][i, AGES.index(t)].astype(float))
    else:
        d = load(HOME / ('prior_earlier.npz' if t == 16384 else 'prior_main.npz'))
        assert d['age'] == t
        def run(i):
            return live(i, t, release(row(d, i)), name, d["after"][i])
    np.testing.assert_array_equal(ids, d['ids'])
    start, wall = process_time(), monotonic()
    records = []
    with ThreadPoolExecutor(2) as pool:
        for i, z in enumerate(pool.map(run, range(count)), 1):
            records.append(z)
            if i == 1 or i % 16 == 0:
                print(stage, name, i, 'CPU wall', round(process_time()-start, 2), round(monotonic()-wall, 2))
    out = {key:np.stack([z[key] for z in records]) for key in records[0]}
    names = names_for(stage, name)
    assert out['level'].shape == (count, len(names), 2, len(KEYS))
    path = HOME / f'{stage}_{name}.npz'
    if count == N:
        store(path, ids=ids, age=t, names=names, keys=KEYS, pair=PAIR, dose=C, **out)
    else:
        old = load(path)
        for k,v in out.items():
            np.testing.assert_array_equal(v, old[k][:count], err_msg=k)
        print('exact replay', stage, name, count, 'learners', len(out), 'arrays')

if __name__ == '__main__':
    experiment(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
