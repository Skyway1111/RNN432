"""Withdraw the forced displacement, transplant compensation, or apply a forecast repair."""
import numpy as np

CROSS = dict(m='mirror', s='sham', n='null')
FILTERS = ('ridge', 'ridge4', 'ridgeK', 'diag')


def normed(v, length):
    norm = np.linalg.norm(v)
    return v*(length/norm) if norm else np.zeros_like(v)


def edits(seed, model, w):
    z, a, c = (w[k].astype(float) for k in 'ZAC')
    o = model['M_O']
    x, y = a-z, c-a
    norm = np.linalg.norm(y)
    assert not np.any(y[o])
    f = model['f_C'][-1]-model['f_Z'][-1]
    f[o] = 0
    rng = np.random.default_rng(1727000+seed%1000)
    out = dict(restore=z+y, reverse=a-y, randomSign=a+y*rng.choice([-1, 1], size=len(z)))
    for key, name in CROSS.items():
        other = w['C'+key].astype(float)-w[name]
        other[o] = 0
        out['cross_'+key] = a+normed(other, norm)
    for name, u in (('pop', f), ('H', model['y_C'][-1]), ('K', model['yk'][-1]),
                    ('Ksame', model['yk_same'][-1]), ('first', model['first'][-1])):
        u = u.copy()
        u[o] = 0
        if name != 'first':
            out['add_'+name] = a+u
        out['nm_'+name] = a+normed(u, norm)
    for name in FILTERS:
        transfer = model[name]
        out['pre_'+name] = a-transfer @ model['d'][-1, o]
        out['post_'+name] = a+transfer @ x[o]
    for dose in (-.5, -.125, .125, .25, .75):
        out[f'dose_{dose:g}'] = z+dose*x
    for b in out.values():
        assert np.isfinite(b).all()
    return out


def tests(choices, predicted):
    z, a, c = (choices[k] for k in 'ZAC')
    n = choices['N']
    changed = z != a
    recovered = changed & (z == c)
    missed = changed & (z != c)
    m = choices['mirror']
    b = choices['restore']
    items = dict(
        after=[m != z, b != z, (m != z) & (b == m), changed & (a == b),
               changed & (b == z), changed & (b != z) & (b != a)],
        preserved=[changed & (n == z), recovered & (n == z),
                   changed & (n != z), recovered & (n != z)])
    for key, guess in predicted.items():
        fz, fa, fc = (guess[k] for k in 'ZAC')
        exact = (z == fz) & (a == fa) & (c == fc)
        call = (fz != fa) & (fz == fc)
        items['triple_'+key] = [recovered, recovered & exact, call, missed, missed & exact,
                                changed & exact, changed & (fz == z) & (fa == a)]
    return {k: np.array([a.mean() for a in row]) for k, row in items.items()}
