"""Independent curvature, numerical controls and NumPy recount of choice endpoints."""
from functools import cache

import numpy as np
import torch

from az import field, response, zoo
from experiment import CACHE, COUNT, digest, draw, fetch, restore, seed
from measure import agreement, changes, vector
from modes import AGE, ARMS, DIM, NORM, RATES, TIMES, grid

EDITS = ('H2F', 'H2S', 'tinyF', 'tinyS', 'ulp')


def split(bank):
    w, m, v = bank['state']
    s = response.scale(v, AGE)
    u = s*m
    model = field.unpack(w, 16, 10)
    x = grid(1805201, 14)
    A = np.zeros((DIM, DIM))
    for i in range(0, len(x), 512):
        p, J = response.jacobian(model, x[i:i+512])
        J *= s
        mean = np.einsum('bn,bnk->bk', p, J)
        rows = (J*np.sqrt(p)[:, :, None]).reshape(-1, DIM)
        A += rows.T @ rows - mean.T @ mean
    lam, q = np.linalg.eigh(A/len(x))
    F = q[:, lam*RATES.sum() >= 1]
    fast = F @ (F.T @ u)
    slow = u-fast
    old = bank['moments'][ARMS.index('cutF')]*s
    ulp = np.nextafter(m.astype('f'), np.float32(0))
    edits = np.stack([slow/s, fast/s, m-(u-old)/s/4096, m-old/s/4096, ulp])
    return dict(edits=edits, stats=np.array([F.shape[1], len(bank['F']), slow @ old, slow @ slow,
                                             old @ old, NORM(slow-old)**2, agreement(slow, old)]))


def controls(i, bank, aux, trial):
    rng = torch.Generator().manual_seed(seed(i, 2))
    arms = {a: restore(i, bank['state'], m) for a, m in zip(EDITS, aux['edits'])}
    out = {'geometry': aux['stats']}
    for t in range(1, 257):
        x, y = draw(rng)
        for arm in arms.values():
            zoo.update(arm, x, y)
        if t not in (4, 64, 256):
            continue
        normal = trial['late'] if t == 256 else trial['actual'][TIMES.index(t)]
        x0 = shared()[0]
        n = pick(normal[0], x0)
        goals = {a: pick(normal[ARMS.index(a)], x0) for a in ('cutF', 'cutS')}
        for a, arm in arms.items():
            cut = 'cutS' if a.endswith('S') else 'cutF'
            target = normal[ARMS.index(cut)]
            z = zoo.flat(arm[0])
            out[f'{t} {a}'] = np.array((*vector(normal[0]-z, normal[0]-target),
                                        *changes(n, goals[cut], pick(z, x0))))
    return out


def pick(w, x):
    a, r, o = field.unpack(w, 16, 10)
    h = np.maximum(x[:, :1]*a, 0)
    for token in x[:, 1:].T:
        h = np.maximum(h @ r.T+token[:, None]*a, 0)
    return (h @ o.T).argmax(1)


@cache
def shared():
    panels = [np.random.default_rng(k).standard_normal((8192, 10)) for k in (1805100, 1805101, 1805102)]
    return np.vstack(panels[:2]), panels[2]


def recount(bank, trial, x):
    def transition(old, new, guess):
        hit = np.count_nonzero((new != old) & (new == guess))
        return [np.count_nonzero(new != old), np.count_nonzero(guess != old), hit]

    counts = []
    for t in (4, 64):
        j = TIMES.index(t)
        arm = dict(zip(ARMS, trial['actual'][j]))
        n, f, s = [pick(arm[a], x) for a in ('N', 'cutF', 'cutS')]
        counts += [np.count_nonzero(f != n), np.count_nonzero(s != n)]
        if t == 4:
            counts.append(np.count_nonzero(n != pick(arm['stepF'], x)))
            for effect in bank['effects'][[0, -1], j, 0]:
                counts += transition(f, n, pick(arm['cutF']+effect, x))
        else:
            reset = pick(arm['Z'], x)
            counts += transition(reset, n, f)+transition(reset, n, s)
            counts += transition(pick(bank['state'][0], x), n, f)
            target = min(NORM(arm[a]-arm['N']) for a in ('cutF', 'cutS'))
            for cut in ('cutF', 'cutS'):
                d = arm[cut]-arm['N']
                counts.append(np.count_nonzero(n != pick(arm['N']+d*target/NORM(d), x)))
    return np.array(counts)


def reference(stats):
    parts = [stats[k][3:4] for k in ('task 4 cutF', 'task 4 cutS', 'task 4 stepF')]
    parts += [stats[k][:3] for k in ('given 4 cutF H', 'given 4 cutF inertia')]
    parts += [stats[k][3:4] for k in ('task 64 cutF', 'task 64 cutS')]
    parts += [stats[k][:3] for k in ('reset 64 cutF', 'reset 64 cutS', 'natural 64 cutF')]
    parts += [stats[k][:1] for k in ('shrunk 64 cutF', 'shrunk 64 cutS')]
    return np.concatenate(parts)


def collect(stage, lo, hi):
    for i in range(lo, hi):
        bank = fetch('freeze', i)
        if stage == 'audit0':
            out = split(bank)
        else:
            trial = fetch('train', i)
            out = controls(i, bank, fetch('audit0', i), trial)
            out['counts'] = np.stack([recount(bank, trial, x) for x in shared()])
        np.savez(CACHE / f'{stage}-{i}.npz', **out)
        if (i+1) % 16 == 0:
            print(stage, i+1, flush=True)


def report():
    from report import alignment, bootstrap, row, transition
    rows = [fetch('audit', i) for i in range(COUNT)]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    with np.load(CACHE / 'statistics.npz') as stats:
        main = dict(stats)
    expected = np.stack([reference({k: v[i] for k, v in main.items()}) for i in range(COUNT)])
    np.testing.assert_array_equal(data['counts'][:, 0], expected)
    b = bootstrap(COUNT)
    print('\nIndependent numerical controls. SHA256', digest(data))
    print('H2 second-moment subtraction Sobol 16384 seed 1805201. tiny removes 1/4096 dose. '
          'ulp rounds every nonzero m coordinate one float32 spacing toward zero (comparator cutF).')
    k, rank, dot, a, v, err, sign = (b @ data['geometry']).T
    row('H2 and H ranks, cosine, relSSE and R sign for Su', k, rank, dot/np.sqrt(a*v), err/v, sign)
    print('Contrasts vs N. R sign cosine relSSE rmsRatio, actual and control disagreement rates, '
          'exact recall precision F1 for original cut answers.')
    for key in data:
        if key not in ('geometry', 'counts'):
            val = (b @ data[key]).T
            row(key, *alignment(val[:5]), *transition(val[5:])[:5])
    print('NumPy independently matched all', expected.size, 'primary counts across all seeds.')
    print('Independent third choice panel seed 1805102, 8192 examples per seed.')
    c = (b @ data['counts'][:, 1]).T
    row('+4 F rate, F/S, stepF/S, H F1 and gain over inertia',
        c[0]/8192, c[0]/c[1], c[2]/c[1], 2*c[5]/(c[3]+c[4]),
        2*c[5]/(c[3]+c[4])-2*c[8]/(c[6]+c[7]))
    row('+64 F rate, F/S, matched F/S, cutS and cutF recall N vs Z, cutF recall N vs fork',
        c[9]/8192, c[9]/c[10], c[20]/c[21], c[16]/c[14], c[13]/c[11], c[19]/c[17])
