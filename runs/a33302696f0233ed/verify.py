"""Recount the principal decisions via native double RNN and replay the first full start."""
from copy import deepcopy
from functools import cache
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from archive import ARCHIVE, KEYS, primary
from az import teachers, zoo
from base import data, digest, draw, log, OBS, params, PILOT, R, restore, vector
from check import derivatives
from forecast import predict
from score import CRITERIA, EVAL, NUMERICAL, PANEL, predstat
from train import audit, run


@cache
def design(seed, n):
    x = torch.from_numpy(np.random.default_rng(seed).standard_normal((n, 10)))
    y = teachers.batch(x)
    return x, y['N'], y['Z']


@torch.no_grad()
def recount(b, validate):
    net = zoo.initialize(0).double()
    o, l = (torch.from_numpy(b[key]) for key in ('O', 'L'))
    w = {k: torch.from_numpy(b[k]).double() for k in (*KEYS, 'f_N', 'f_Z')}
    effect = torch.from_numpy(b['g']*b['d'])[R]
    np.testing.assert_array_equal(effect.argsort(descending=True)[:16]+16, o)
    np.testing.assert_array_equal(effect.argsort()[:16]+16, l)
    for key in ('C', 'P', 'J', 'S', 'B'):
        assert torch.equal(w[key][o], w['N'][o])
    mask = torch.ones(432, dtype=torch.bool)
    mask[o] = False
    mask[b['release']] = False
    assert torch.equal(w['S'][mask], w['Z'][mask])
    for pre in ('', 'f_'):
        w[pre+'A'] = w[pre+'Z'].clone()
        w[pre+'A'][o] = w[pre+'N'][o]
    w['mirror'] = 2*w['Z']-w['A']
    w['e_L'] = w['Z'].clone()
    v = w['N'][l]-w['Z'][l]
    w['e_L'][l] += v*(w['Z']-w['A']).norm()/v.norm()
    worst = 0.
    stats = {}
    saved = data('score', int(b['seed'])) if validate else None

    def add(key, val, half=True):
        stats[key] = stats.get(key, 0.)+float(val)/(2 if half else 1)

    for i, seed in enumerate((*EVAL, NUMERICAL)):
        x, n, z = design(seed, PANEL if i < 2 else 2*PANEL)
        lp, choice = {}, {}
        for key, value in w.items():
            if i == 2 and key not in ('f_Z', 'f_A'):
                continue
            torch.nn.utils.vector_to_parameters(value, net.parameters())
            u = net[1](net[0](x[..., None])[1][0])
            lp[key] = u.log_softmax(1)
            choice[key] = u.argmax(1)
        base = 'Z' if i < 2 else 'f_Z'
        for key, u in lp.items():
            if i < 2 and key.startswith('f_'):
                continue
            delta = lp[base]-u
            at = torch.arange(len(x))
            metrics = dict(
                ceN=-u[at, n].mean(), ceZ=-u[at, z].mean(), alpha=(u[at, n]-u[at, z]).mean(),
                kl=(lp[base].exp()*delta).sum(1).mean(),
                accN=(choice[key] == n).double().mean(), accZ=(choice[key] == z).double().mean(),
                chg=(choice[key] != choice[base]).double().mean())
            for name, val in metrics.items():
                add(key+'.'+name, val, i < 2)
                if validate and i < 2:
                    ref = saved[f'a64_{key}_{i}'][CRITERIA.index(name)]
                    worst = max(worst, abs(float(val)-ref))
        if i < 2:
            diff = choice['Z'] != choice['A']
            hit = (choice['Z'] == choice['f_Z']) & (choice['A'] == choice['f_A'])
            add('joint', (hit & diff).double().mean())
            add('called', (choice['f_Z'] != choice['f_A']).double().mean())
            if validate:
                worst = max(worst, abs(float((hit & diff).double().mean())-
                                       saved[f'pair_A_f_{i}'][3]))
    assert worst < 1e-10, worst
    return stats, worst


def independent_training(seed, b, m, raw):
    """Different implementation: differentiate CE wrt logits then apply an explicit VJP."""
    state, rng = restore(seed, b)
    branches = {k: deepcopy(state) for k in 'NZCSPJ'}
    o = m['M_O']
    copy = np.setdiff1d(np.arange(432), np.r_[o, m['S_S']])

    def output(net):
        return net[1](net[0](x[..., None])[1][0])

    for t in range(1, 65):
        x, y = draw(rng)
        old = vector(branches['Z'])
        for key, st in branches.items():
            net, opt, scheduler = st
            if key in 'PJ':
                alternate = deepcopy(net)
                alternate[0].weight_hh_l0.detach().view(-1)[o-16] = old[o]
                left, right = (alternate, net) if key == 'P' else (net, alternate)
                source = output(right).detach().requires_grad_()
                (grad,) = torch.autograd.grad(cross_entropy(source, y['Z']), source)
                dv = torch.autograd.grad(output(left), tuple(left.parameters()), grad_outputs=grad)
                for p, v in zip(params(st), dv):
                    p.grad = v
                opt.step()
                scheduler.step()
            else:
                zoo.update(st, x, y['N' if key == 'N' else 'Z'])
            if key not in 'NZ':
                v = vector(st)
                v[o] = vector(branches['N'])[o]
                if key == 'S':
                    v[copy] = vector(branches['Z'])[copy]
                torch.nn.utils.vector_to_parameters(v, net.parameters())
            if t in OBS:
                np.testing.assert_array_equal(vector(st), raw[key][OBS.index(t)])
    log('independent N,Z,C,S,P,J with explicit VJP exactly equal at', OBS, 'seed', seed)


def replay(seed, b=None, validate=False):
    b = data('fork', seed) if b is None else b
    derivatives(b['fork'][0])
    m = predict(seed, b, True)
    if validate:
        stored = data('pred', seed)
        for key, value in m.items():
            np.testing.assert_array_equal(value, stored[key])
        guess = data('guess', seed)
        for key, value in predstat(m, b['fork']).items():
            np.testing.assert_array_equal(value, guess[key])
    raw = run(seed, m, b, continuous=True)
    rep = run(seed, m, b, repeat=True)
    for name, row in (('trial', raw), ('repeat', rep)):
        audit(m, row)
        if validate:
            saved = data(name, seed)
            for key, val in row.items():
                np.testing.assert_array_equal(val, saved[key])
        else:
            for key in KEYS:
                if key in row and name == 'trial':
                    np.testing.assert_array_equal(row[key][-1], b[key])
        log('full replay', name, digest(*row.values()))
    independent_training(seed, b, m, raw)


def main(dev=False, validate=False):
    if dev:
        batch = primary(range(PILOT, PILOT+2))
    else:
        with np.load(ARCHIVE) as pack:
            batch = {k: pack[k] for k in pack.files if not k.startswith('hash_')}
    log('primary archive', digest(*batch.values()))
    rows = [{k: a[i] for k, a in batch.items()} for i in range(len(batch['seed']))]
    replay(int(rows[0]['seed']), rows[0], validate)
    results, err = zip(*(recount(b, validate) for b in rows))
    log('independent native checks', len(rows), 'starts',
        'max abs vs score.py' if validate else 'archive only', max(err) if validate else '')
    v = {k: np.array([row[k] for row in results]) for k in results[0]}
    delta = batch['Z'].astype(float)-batch['N']
    hit = .5+.5*np.sign(delta)*np.sign(batch['d'])
    r_hit = hit[:, R].mean(1)
    o_hit = np.take_along_axis(hit, batch['O'], axis=1).mean(1)
    comp = batch['C'].astype(float)-batch['Z']
    np.put_along_axis(comp, batch['O'], 0., axis=1)
    x, y = comp[:, R], batch['y'][:, R]
    dot = (x*y).sum(1)
    xx, yy = (x*x).sum(1), (y*y).sum(1)
    print('native sign R and O, compensation cosine',
          r_hit.mean(), o_hit.mean(), dot.sum()/np.sqrt(xx.sum()*yy.sum()))
    print('native KL recovery C S grad rand mag',
          *(1-v[k+'.kl'].sum()/v['A.kl'].sum() for k in ('C','S','grad','rand','mag')))
    # Independently index the paired starts without the bootstrap count matrix.
    idx = np.random.default_rng(1725100).integers(len(x), size=(20000,len(x)))
    def boot(values):
        return values[idx].mean(1)
    for k, dist in (
        ('A Δα', boot(v['A.alpha']-v['Z.alpha'])),
        ('A ΔCE_Z', boot(v['A.ceZ']-v['Z.ceZ'])),
        ('A changes', boot(v['A.chg'])),
        ('C cosine', boot(dot)/np.sqrt(boot(xx)*boot(yy))),
        ('S KL recovery', 1-boot(v['S.kl'])/boot(v['A.kl'])),
        ('S−grad', boot(v['grad.kl']-v['S.kl'])/boot(v['A.kl'])),
        ('joint recall', boot(v['joint'])/boot(v['A.chg']))):
        print('native 95%', k, *np.quantile(dist,[.025,.975]))
    for arm in ('A', 'C', 'S', 'P', 'J', 'rand', 'mag', 'grad', 'B', 'mirror', 'e_L'):
        print('native', arm, 'mean Δα,ΔCE_Z,ΔaccN,ΔaccZ,KL,change', *(
            f'{(v[arm+"."+k]-v["Z."+k]).mean():.10f}'
            for k in ('alpha', 'ceZ', 'accN', 'accZ', 'kl', 'chg')))
    print('native population forecast joint recall precision',
          v['joint'].sum()/v['A.chg'].sum(), v['joint'].sum()/v['called'].sum())
    for k in ('alpha', 'ceZ'):
        actual = v['A.'+k]-v['Z.'+k]
        f = v['f_A.'+k]-v['f_Z.'+k]
        print('native forecast', k, 'mean, squared-error gain', f.mean(),
              1-np.sum((actual-f)**2)/np.sum(actual**2))


if __name__ == '__main__':
    main('dev' in sys.argv, 'validate' in sys.argv)
