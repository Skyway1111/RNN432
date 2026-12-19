"""Exploratory update-norm controls and the observed post-warmup escape."""
import numpy as np

import gauge as g
import sectors

PROJECT = ['dirB', 'dirS', 'magB', 'magS']


def proposed(lib, seed, design):
    j, count, arms = design
    specs = [arms['E'+k[-1]] for k in PROJECT]
    path, dense = g.trajectories(lib, seed+1700000, specs, g.STEPS, project=j)
    meta = [[seed, seed+1700000, j, count, k, a, d] for k, (a, d) in enumerate(g.crossing_times(dense, j))]
    return np.array(meta), path, np.empty((0, 22))


def check_project(lib):
    worst = 0.
    for s in [1, 2, 4]:
        j, _, arms = g.design(g.init(s))
        w, h, _ = map(np.stack, zip(*(arms['E'+k[-1]] for k in PROJECT)))
        state = g.start(w)
        xy = np.random.default_rng(s).standard_normal((96, 2, 1024))
        path = np.empty((len(xy), 4, 10))
        lib.project(0, len(xy), j, xy, state, path, h)
        # Compute candidate updates directly from independent calls at the realized states.
        m = np.zeros_like(w)
        v = m.copy()
        group = np.array([j, j+6, j+8])
        for step, (x, new) in enumerate(zip(xy, path)):
            grad = np.stack([g.gradient(lib, z, x) for z in w])
            m = .9*m+.1*grad
            v = .999*v+.001*grad**2
            a = m/(1-.9**(step+1))
            b = np.sqrt(v/(1-.999**(step+1)))
            u, y = a/(b+1e-8), a/(b+1e-8*h)/h
            def norm(z):
                return np.linalg.norm(z[:, group], axis=1, keepdims=True)
            ratio = norm(u)/norm(y)
            target = u.copy()
            target[:2, group] = y[:2, group]*ratio[:2]
            target[2:, group] = u[2:, group]/ratio[2:]
            lr = .04/np.sqrt(2)*(step/16384)*.01**(2*step/2**20)
            expected = w*(1-lr*.001)-lr*target
            worst = max(worst, abs(new-expected).max())
            w = new
    assert worst < 1e-12
    print('Exploratory direction/magnitude update formula 3×4×96 development steps, max error', worst)


def trace_escape(lib, designs):
    seed = 831009
    j, count, arms = designs[seed]
    init = arms['S'][0]
    rng = np.random.default_rng(seed+1700000)
    state = g.start([init])
    n = g.FULL[-1]
    w = np.empty((n+1, 10))
    w[0] = init
    saved = {}
    for t in range(0, n, 512):
        saved[t] = state.copy(), rng.bit_generator.state
        data = rng.standard_normal((512, 2, 1024))
        w[t+1:t+513] = g.advance(lib, t, data, state)[:, 0]
    events, timeline, change = [], [], []
    for k in range(2):
        a = w[:, k]
        b = w[:, 1-k]
        valid = (a[:-1]*b[:-1] > 0) & (a[1:]*a[:-1] < 0) & (b[1:]*b[:-1] > 0)
        hits = np.flatnonzero(valid[g.WARM:n-256])+g.WARM+1
        flips = np.flatnonzero(np.diff(np.sign(g.read(w[g.WARM:])[:, k])))+g.WARM+1
        change.append([k, len(hits), hits[0] if len(hits) else -1, hits[-1] if len(hits) else -1,
                       len(flips), flips[0] if len(flips) else -1, flips[-1] if len(flips) else -1])
        for t in hits:
            t = int(t)
            p = int(np.sign(a[t-1]))
            lo = t-t%512
            state, rng.bit_generator.state = saved[lo]
            state = state.copy()
            data = rng.standard_normal((t-lo+256, 2, 1024))
            if lo < t:
                g.advance(lib, lo, data[:t-lo], state)
            event = g.at_event(lib, w, k, t, p, state, data[t-lo:])
            events.append([seed, g.NAMES.index('S'), k, *event])
            if t in (hits[0], hits[-1]):
                for step in [t-1, t, t+1, t+256]:
                    timeline.append([step, *w[step]])
    return np.array(change), np.array(timeline), np.asarray(events).reshape(-1, 22), w[g.FULL]


def late_report(tmp, long, digest, costs):
    with np.load(tmp/'late.npz') as z:
        assert str(z['digest']) == digest
        costs['late'] = z['cost']
        np.testing.assert_array_equal(z['path'], long.path[long.idx('S', [831009])[0]])
        print('\nPost hoc 831009 S. Entries after 16384 from common input signs, through end−256.')
        print('j n_entries first last n_d_flips first last (through end for d)')
        for row in z['meta']:
            print(*row)
        print('Event rows use raw Q columns (arm 2 = S). Intact 256-step replay and full snapshots identical.')
        for row in z['events']:
            print(' '.join(f'{x:.12g}' for x in row))
        print('First/last entries: step side tie acc CE Wi[2] Wh[4] Wo[4]')
        for step, *weights in z['timeline']:
            w = np.asarray(weights)
            side, result = sectors.evaluate(w[None])
            print(int(step), side[0], *(f'{x:.12g}' for x in [*result[0, [1, 3, 5]], *w]))
