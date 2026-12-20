"""Does a table of isolated-leader responses retrieve the benefit of grouping by live tie choices?"""
import sys

import numpy as np

from az import field
from az.estimators import hybrid as h
from cuts import jitter
from geometry import cells, latin, masses, models, winners
from study import FINAL, HERE, large

NAMES = ("stock", "order", "label", "role", "pulse", "sham", "mass", "pulse+mass", "ties")


def choice(w, x, idx):
    a, r, o = field.unpack(w, 16, 10)
    labels = idx[:, [1, 2, 0]]
    n = len(x)
    rows = np.arange(n)
    X = np.repeat(x, 2, axis=0)
    X[np.arange(2*n), np.repeat(idx[:, 2], 2)] = x[rows[:, None], idx[:, [1, 0]]].ravel()
    z = np.zeros((2*n, len(a)))
    for v in X.T:
        z = np.maximum(z@r.T+v[:, None]*a, 0)
    winner = (z@o.T).argmax(1).reshape(n, 2)
    return winner[..., None] == labels[:, None]


def pulse(w):
    idx = h.ROLES[h.ROLES[:, 2] <= 5]
    x = np.zeros((len(idx), 10))
    x[np.arange(len(idx))[:, None], idx[:, :2]] = [1., .75]
    code = choice(w, x, idx)
    spec = np.column_stack((np.full(len(idx), 2), idx[:, 2])).astype(np.int32)
    trial = np.zeros((len(idx)*2, 3))
    trial[:, 0] = np.tile([.75, 1.], len(idx))
    charge = h.points(w, x, spec, trial)[:, 1].sum()
    return code, charge+h.LINE*len(idx)+h.NODE*len(trial)


def acquire(pilot=False, dest=HERE):
    weights = models(FINAL)
    lookup, charge = zip(*(pulse(w) for w in weights))
    roles = h.ROLES[h.ROLES[:, 2] <= 5]
    ix = np.zeros((10, 10, 10), int)
    ix[tuple(roles.T)] = np.arange(len(roles))
    count, repeats = (2, 2) if pilot else (256, 16)
    data = np.empty((count, 5, len(NAMES)+2))
    for j in range(count):
        seed = 5488799 if pilot else 5488500
        g = large([seed, j], 0)
        c = cells(g, h.POINTS[g.idx[:, 2]-2])
        r, b = c.row, c.band
        i, l, _ = g.idx[r].T
        label = g.idx[r, (b+1) % 3]
        role = ix[tuple(g.idx.T)]
        mass = np.digitize(c.weight*len(g.x), [.10, .20, .30])
        sham = np.arange(len(roles))
        rng = np.random.default_rng([seed+1, j])
        for k in range(2, 6):
            mask = roles[:, 2] == k
            sham[mask] = rng.permutation(sham[mask])

        def bit(response):
            return (b != 2)*response[r, 0, b]+2*(b != 0)*response[r, 1, b]

        for s, w in enumerate(weights):
            predicted = bit(lookup[s][role])
            shifted = bit(lookup[s][sham[role]])
            actual = bit(choice(w, g.x, g.idx))
            code = [0, i < l, label, role[r], predicted, shifted, mass, predicted*4+mass, actual]
            full = winners(w, g, False)[0]
            f = c.intersect(full)
            G = 1-np.average((1-masses(full, len(g.x)).sum(1))*g.tilt, weights=g.weight)
            for t, value in enumerate(code):
                group = c.group*40+value
                data[j, s, t] = latin(f, c.weight, group)[0].sum()
            rng2 = np.random.default_rng([seed+2, j, s])
            errors = []
            for _ in range(repeats):
                spec, trial = jitter(g, c._replace(group=c.group*4+predicted), rng2)
                hit, work = h.points(w, g.x, spec, trial).T
                errors.append(1-np.average((1-hit)*g.tilt, weights=g.weight)-G)
            data[j, s, -2:] = np.mean(np.square(errors)), work.sum()+h.SETUP+len(g.x)*h.LINE+len(c.row)*h.NODE
        if (j+1) % 64 == 0:
            print("pulse", j+1, flush=True)
    if not pilot:
        np.savez_compressed(dest/"roles.npz", metrics=data, extra=charge)


def score():
    from score import bounds
    with np.load(HERE/"roles.npz") as z:
        x = z["metrics"]
        extra = z["extra"]
    def stats(a):
        v = a[..., :len(NAMES)]
        return np.concatenate((v[..., 1:]/v[..., :1],
                               ((v[..., :1]-v[..., [1, 4]])/(v[..., :1]-v[..., -1:])),
                               a[..., -2:-1]/v[..., 4:5]), -1)
    ci, z = bounds(x.mean(1), stats, 5489014)
    print("Roles, 256 grids x 5 models x 16 pulse replays, 95% simultaneous", z)
    for key, row in zip((*NAMES[1:], "order fraction", "pulse fraction", "empirical/predicted"), ci):
        print(key, row.round(6))
    print("per model pulse charge incl 720+72 geometry, share of point work", extra, (extra/x[..., -1].mean(0)).round(6))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        acquire(sys.argv[1] == "pilot", HERE if len(sys.argv) < 3 else HERE/sys.argv[2])
