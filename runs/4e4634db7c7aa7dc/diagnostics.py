"""Post-score tests on optimizer responders and unusual readout signs."""
import numpy as np

from predict import CUT, SEEDS
from recount import labels
from train import OFFSET, kernel, run

LATE = np.array([0, 16384, 32768, 65536, 131072])


def split_v(fork, seed, controls=True):
    """Clear m and Wi v. Then clear neither, both, only R or only readout v."""
    rng = np.random.default_rng(int(seed)+OFFSET)
    st = np.repeat(fork[None], 4, axis=0)
    st[:, 1] = 0
    st[:, 2, :2] = 0
    st[1, 2] = 0
    st[2, 2, 2:6] = 0
    st[3, 2, 6:] = 0
    if not controls:
        st = st[2:]
    k, buf = kernel(), np.empty((512, len(st), 10))
    for t in range(0, 16384, 512):
        data = rng.standard_normal((512, 2, 1024))
        if t >= CUT:
            k.train(t, 512, len(st), data, st, buf)
    return st[:, 0]


def match_controls(w, excluded):
    y = labels(w)
    mixed = (y[..., None]*(w[..., 8:]-w[..., 6:8]) > 0).any(-1) & (abs(y) == 1)
    size = np.log(abs(w[..., :2]).min(-1))
    available = np.ones(len(w), bool)
    available[excluded] = False
    cases = np.argwhere(mixed & available[:, None])
    available[mixed.any(1)] = False
    pairs = []
    for i, j in cases:
        candidates = np.flatnonzero(available & (y[:, j] == y[i, j]))
        k = candidates[np.argmin(abs(size[candidates, j]-size[i, j]))]
        available[k] = False
        pairs.extend([(i, j), (k, j)])
    return np.array(pairs).T


def diagnose(tmp, base, excluded, starts, pool):
    fork, zero, weights = [], [], []
    for key in base:
        with np.load(tmp/(key+'.npz')) as z:
            fork.extend(z['fork'])
            weights.extend(z['path'][:, -1, :2])
            zero.extend(zip(z['sub'], z['more'][:, -1, 2:4]))
    weights = np.stack(weights)
    with np.load(tmp/'restore.npz') as z:
        ids = z['idx']
        wi = z['final'][:, 2:4]
    z = dict(zero)
    clear = np.stack([z[i] for i in ids])
    row, arm = np.nonzero(labels(wi) != labels(clear))
    idx = ids[row]
    parts = np.stack(list(pool.map(split_v, np.stack(fork)[idx, arm], SEEDS[idx])))
    np.testing.assert_array_equal(parts[:, 0], wi[row, arm])
    np.testing.assert_array_equal(parts[:, 1], clear[row, arm])

    def extend(i, a):
        return run(starts[i], int(SEEDS[i])+OFFSET, 2, LATE)[0][:, a]

    case, side = match_controls(weights, excluded)
    path = np.stack(list(pool.map(extend, case, side)))
    np.testing.assert_array_equal(path[:, 1], weights[case, side])
    return dict(idx=idx, arm=arm, parts=parts, case=case, side=side, path=path)


def inspect(data):
    from analysis import NAME, support
    from train import ARMS

    a, z, r, o = support(data['parts'])[:, :, 0].T
    assert np.all(a != z)
    print('\nPost-score, selected only where the two preceding forks differ. '
          'After m and Wi v cleared, can removing R v or Wo v reproduce clearing both?')
    print('Matched both reference weights bitwise. Independent starts, arm endpoints',
          len(np.unique(data['idx'])), len(a))
    for j in (0, 1):
        keep = data['arm'] == j
        print(ARMS[j], 'R alone, Wo alone, either, neither', *[
            sum(keep & ((r == z) == x) & ((o == z) == y)) for x,y in ((1,0), (0,1), (1,1), (0,0))])
    print('Effect conditional on observed changes only. No estimate of overall efficacy.')
    path, case, side = (data[k] for k in ('path','case','side'))
    out = support(path[:, 1:])[:, :, 0]
    w = path[:, 1]
    d = w[:, 8:]-w[:, 6:8]
    print('\nPost-score, primary one-sided mixed readouts vs closest distinct unmixed log min|Wi| '
          'in same arm and side, greedy in seed order. Exclude balanced long seeds.')
    print('seed arm mixed min|Wi| max(qd) support at', *LATE[1:])
    for i, (s, j, a, b, row) in enumerate(zip(SEEDS[case], side, w[:, :2], d, out)):
        print(s, ARMS[j], int(i%2 == 0), f'{min(abs(a)):.9g}', f'{max(row[0]*b):.6g}', *(NAME[y] for y in row))
    print('Final both mixed vs control', np.sum(out[:, -1].reshape(-1, 2) == 0, axis=0), 'of', len(out)//2)


def screen(tmp, base, F, H, half, pool):
    """Remove response selection. Reuse any matching split-v branches."""
    peers = np.flatnonzero((F == 0) != (H == 0))
    idx = peers[:128] if half == 0 else peers[128:]
    arm = (F[idx] == 0).astype(int)
    with np.load(tmp/'diagnose.npz') as z:
        known = dict(zip(zip(z['idx'], z['arm']), z['parts'][:, 2:]))
    fork = []
    for key in base:
        with np.load(tmp/(key+'.npz')) as z:
            fork.extend(z['fork'])

    def endpoint(i, j):
        if (i, j) in known:
            return known[i, j]
        return split_v(fork[i][j], SEEDS[i], controls=False)

    parts = np.stack(list(pool.map(endpoint, idx, arm)))
    return dict(idx=idx, arm=arm, parts=parts)


def readout_vs_recurrent(screened, restored, sub, pred, other, rng):
    from analysis import support, table

    idx, arm = screened['idx'], screened['arm']
    assert np.all(np.abs(pred[idx, arm]) == 1)
    n = len(idx)
    row = np.searchsorted(restored['idx'], idx)
    w = restored['final'][row, 2+arm]
    neither = support(w)[:, 0]
    r, o = support(screened['parts'])[:, :, 0].T
    all_v = other[np.searchsorted(sub, idx), 2+arm]
    print('\nPost-score, select predicted one-sided arm before looking at its response. '
          'First moments and Wi v cleared in all cases. Accuracy counts by additional v removed.')
    rows = {}
    for name, result in [('neither',neither), ('R',r), ('Wo',o), ('both',all_v)]:
        rows[name] = (result == pred[idx, arm])*1.
        print(name, int(rows[name].sum()), 'of', n, 'U,D', *[int(rows[name][arm == a].sum()) for a in (0,1)])
    for a,b in [('R','neither'), ('Wo','neither'), ('Wo','R'), ('both','Wo')]:
        rows[a+' minus '+b] = rows[a]-rows[b]
    table('One-sided forecast hits, by initialization', rows, rng)
