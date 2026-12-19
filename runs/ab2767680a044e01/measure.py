"""Per-start sufficient statistics. A choice hit means the exact new answer."""
from functools import cache
import time

import numpy as np
import torch

from az.response import scale
from experiment import CACHE, COUNT, EXTEND, REPEAT, digest, fetch
from modes import AGE, ARMS, BLIND, DIM, METHODS, NORM, RATES, TIMES, random_split

REC = slice(16, 272)
CHOICE = (1, 4, 16, 64, 256)


@cache
def panel():
    x = np.vstack([np.random.default_rng(s).normal(size=(8192, 10)) for s in (1805100, 1805101)])
    return torch.from_numpy(x.T.copy()), x.argsort(1)[:, -2]


def logits(w):
    xt, _ = panel()
    a, r, o = torch.from_numpy(w).split([16, 256, 160])
    h = (xt[0, :, None]*a).relu_()
    for j in xt[1:]:
        h = (h @ r.reshape(16, 16).T).addcmul_(j[:, None], a).relu_()
    return h @ o.reshape(10, 16).T


def choice(w):
    return logits(w).argmax(1).numpy()


def agreement(x, y):
    return .5+.5*np.mean(np.sign(x[REC])*np.sign(y[REC]))


def vector(x, y):
    """Predicted versus actual physical weight difference."""
    return agreement(x, y), x @ x, y @ y, x @ y, (x-y) @ (x-y)


def match_movement(x, y):
    length = NORM(x)
    return x*(NORM(y)/length) if length else x


def changes(base, end, pred, old=None):
    """With a predicted old answer, both sides of a transition have to match."""
    _, y = panel()
    did = base != end
    called = (base if old is None else old) != pred
    correct = pred == end
    pair = correct if old is None else correct & (base == old)
    hit = did & pair
    wrong = end != y
    fixed = did & ~wrong
    lost = did & (base == y)
    return (did.sum(), called.sum(), hit.sum(), (did & wrong).sum(), (hit & wrong).sum(),
            fixed.sum(), (fixed & pair).sum(), lost.sum(), (lost & pair).sum(), (~did & pair).sum(),
            pair.sum(), wrong.sum(), (pair & wrong).sum())


def record(bank, other, trial, out):
    w, m, v = bank['state']
    s, F = scale(v, AGE), bank['F']
    u = s*m
    fast = (F @ u) @ F
    slow = u-fast
    z = (trial['actual'][-1, 0]-w)/s
    zf = (F @ z) @ F
    zn = z-zf
    out['geometry'] = [len(F)/DIM, fast @ fast, u @ u, -slow @ zn, slow @ slow, zn @ zn,
                       -fast @ zf, zf @ zf, z @ z, bank['lam'][-1]*RATES.max()]
    arm = dict(zip(ARMS, trial['actual'][-1]))
    distilled = arm['D']-arm['C']
    delta = arm['N']-arm['Z']
    out['copy effect'] = vector(distilled, delta)
    for name, value in [('D-C', distilled), ('N-Z', delta)]:
        a = value/s
        out['copy share '+name] = [NORM(F @ a)**2, a @ a]
    raw = {a: -s*s*bank['moments'][ARMS.index(a)] for a in
           ('cutF', 'cutS', 'N', 'haarF', 'condF', 'uniformF', 'diagF', 'scrambleF')}
    raw['other'] = -scale(other['state'][2], AGE)**2*other['moments'][ARMS.index('cutF')]
    forecasts = {k: a[-1] for k, a in zip(BLIND, bank['blind'])}
    forecasts['D'] = trial['actual'][-1, ARMS.index('D')]-w
    forecasts['repeatN'] = trial['repeat'][-1, 0]-w
    for t in ('N', 'Z'):
        goal = trial['actual'][-1, ARMS.index(t)]-w
        for name, delta in (raw | forecasts).items():
            out[f'record {t} {name}'] = vector(delta, goal)


def movement(tag, arm, bank, other, out):
    w, _, v = bank['state']
    s = scale(v, AGE)
    base = arm['N']
    z = (base-w)/s
    dz = (base-arm['Z'])/s
    for a in arm:
        if a == 'N' or a.startswith('D') or a == 'C':
            continue
        d = base-arm[a]
        b = d/s
        out[f'move {tag} {a}'] = (b @ b, z @ z, b @ z, d @ d, (base-w) @ (base-w),
                                  agreement(arm[a]-w, base-w), agreement(d, base-w))
    f, g = (base-arm['cutF'])/s, (base-arm['cutS'])/s
    h = f+g-dz
    out[f'interaction {tag}'] = [h @ h, dz @ dz, f @ g, f @ f, g @ g]
    if 'revF' in arm:
        for k, d in zip('FS', (f, g)):
            rev = (base-arm['rev'+k])/s
            out[f'reverse {tag} {k}'] = vector(rev, 2*d)
    if tag == '256':
        return
    j = TIMES.index(int(tag.lstrip('r')))
    for k, cut in enumerate(('cutF', 'cutS')):
        target = base-arm[cut]
        forecasts = {a: f[j, k] for a, f in zip(METHODS, bank['effects'])}
        forecasts['other'] = other['effects'][0, j, k]
        if 'D' in arm:
            forecasts['D'] = arm['D']-arm['D'+cut]
        for a, delta in forecasts.items():
            out[f'effect {tag} {cut} {a}'] = vector(delta, target)


def projected(t, arm, bank, picked, base, rng, out):
    """Diagnose the realized displacement, using both actual endpoints."""
    s, F = scale(bank['state'][2], AGE), bank['F']
    for key in ('fork', 'Z', 'cutF', 'cutS'):
        origin = bank['state'][0] if key == 'fork' else arm[key]
        old = base if key == 'fork' else picked[key]
        z = (arm['N']-origin)/s
        fast = (F @ z) @ F
        share = fast @ fast/(z @ z)
        _, sham = random_split(z, len(F), share, rng)
        out[f'point {t} {key}'] = (fast @ fast, z @ z)
        for name, d in (('F', fast), ('S', z-fast), ('shamF', sham), ('shamS', z-sham)):
            out[f'project {t} {key} {name}'] = changes(old, picked['N'], choice(origin+s*d))


def decisions(t, arm, bank, other, repeat, rng, out):
    _, y = panel()
    base = choice(bank['state'][0])
    score = {a: logits(v).log_softmax(1) for a, v in arm.items()}
    picked = {a: v.argmax(1).numpy() for a, v in score.items()}
    n = picked['N']
    p = score['N'].exp()
    for a, z in score.items():
        agree = n == picked[a]
        out[f'task {t} {a}'] = [(picked[a] == y).mean(), -z.numpy()[np.arange(len(y)), y].mean(),
                                 (p*(score['N']-z)).sum().item()/len(y), (~agree).sum(),
                                 (~agree & (n == y)).sum(), (~agree & (picked[a] == y)).sum()]
    for a in ('Z', 'cutF', 'cutS', 'revF', 'revS'):
        out[f'natural {t} {a}'] = changes(base, n, picked[a])
    for a in ('cutF', 'cutS', 'revF', 'revS'):
        out[f'reset {t} {a}'] = changes(picked['Z'], n, picked[a])
    if t in (4, 64, 256):
        projected(t, arm, bank, picked, base, rng, out)
    if t == 256:
        return
    j = TIMES.index(t)
    r = {a: choice(v) for a, v in repeat.items()}
    out[f'natural {t} repeat'] = changes(base, n, r['N'])
    for a in ('cutF', 'cutS'):
        out[f'repeat {t} {a}'] = changes(r['Z'], r['N'], r[a])
    if t not in (4, 16, 64):
        return
    blind = {a: bank['state'][0]+f[j] for a, f in zip(BLIND, bank['blind'])}
    pred = {a: choice(v) for a, v in blind.items()}
    for a, guess in pred.items():
        out[f'natural {t} {a}'] = changes(base, n, guess)
    out[f'natural {t} D'] = changes(base, n, picked['D'])
    out[f'reset {t} D-C'] = changes(picked['Z'], n, choice(arm['Z']+(arm['D']-arm['C'])))
    distance = min(NORM(arm['N']-arm[a]) for a in ('cutF', 'cutS'))
    for k, a in enumerate(('cutF', 'cutS')):
        d = arm['N']-arm[a]
        shrunk = arm['N']-d*(distance/NORM(d)) if NORM(d) else arm['N']
        out[f'shrunk {t} {a}'] = [(choice(shrunk) != n).sum(), distance, NORM(d)]
        target = picked[a]
        effects = {method: v[j, k] for method, v in zip(METHODS, bank['effects'])}
        effects['other'] = other['effects'][0, j, k]
        effects['D'] = arm['D']-arm['D'+a]
        effects['repeat'] = repeat['N']-repeat[a]
        for method in ('inertia', 'H', 'uniform'):
            effects[method+'Length'] = match_movement(effects[method], d)
        for name, delta in effects.items():
            out[f'given {t} {a} {name}'] = changes(target, n, choice(arm[a]+delta))
        for b in ('copy', 'signal', 'mean'):
            out[f'joint {t} {a} {b}'] = changes(target, n, pred[b], choice(blind[b]-effects['H']))
        out[f'joint {t} {a} D'] = changes(target, n, picked['D'], picked['D'+a])
        out[f'joint {t} {a} repeat'] = changes(target, n, r['N'], r[a])


def scores(bank, other, trial, i=-1):
    out = {}
    rng = np.random.default_rng(1819006 if i == -1 else 1805300+i)
    record(bank, other, trial, out)
    for t, actual, second in zip(TIMES, trial['actual'], trial['repeat']):
        arm, repeat = dict(zip(ARMS, actual)), dict(zip(REPEAT, second))
        movement(str(t), arm, bank, other, out)
        movement('r'+str(t), repeat, bank, other, out)
        if t in CHOICE:
            if t == 1:
                arm = {a: arm[a] for a in EXTEND}
            decisions(t, arm, bank, other, repeat, rng, out)
    late = dict(zip(EXTEND, trial['late']))
    movement('256', late, bank, other, out)
    decisions(256, late, bank, other, None, rng, out)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def run():
    start = time.process_time()
    rows = []
    a = fetch('freeze', 0)
    for i in range(COUNT):
        b = fetch('freeze', (i+1) % COUNT)
        rows.append(scores(a, b, fetch('train', i), i))
        a = b
        if (i+1) % 16 == 0:
            print('scored', i+1, 'CPU s', round(time.process_time()-start, 2), flush=True)
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    print('Sufficient statistics SHA256', digest(data), flush=True)
    np.savez(CACHE / 'statistics.npz', **data)
    from report import report
    report(data)
