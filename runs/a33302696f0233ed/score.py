"""Independent Gaussian panels. Statistics keyed by intervention and anchored at stock Z."""
from functools import lru_cache
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax

from arms import snapshots
from az import teachers
from base import data, digest, log, OBS, save
from field import split
import repair
from train import weights

PANEL = 8192
NUMERICAL = 1724200
EVAL = (1725000, 1725001)
CORE = ('N', 'Z', 'A', 'C', 'P', 'J', 'S', 'mirror', 'null', 'grad', 'rand', 'a_L')
PROBES = ('N', 'Z', 'A', 'C', 'S')
RIVALS = ('e_L', 'e_G', 'e_U', 'e_W', 'e_D', 'e_H', 'e_F', 'mirror', 'sham', 'null')
CRITERIA = ('alpha', 'ceZ', 'ceN', 'accN', 'accZ', 'q', 'kl', 'linearZ', 'support',
            'binaryZ', 'eligible', 'logit2', 'drift2', 'angular', 'scaledCE', 'scaledKL',
            'ties', 'chg', 'toN', 'keepZ', 'third', 'recZ', 'recErr', 'recNew', 'breakZ',
            'cturn', 'dturn', 'strictN', 'strictZ', 'gainN', 'lossN', 'gainZ', 'lossZ',
            'oppose', 'adverse', 'rowImprove', 'rowBoth', 'rowHarm', 'switch',
            'new', 'mis', 'newErr', 'aNew', 'zNewErr', 'align', 'changeN')


@lru_cache(maxsize=8)
def panel(seed, n=PANEL):
    x = np.random.default_rng(seed).standard_normal((n, 10))
    y = teachers.labels(x)
    return x, y['N'], y['Z']


def logits(w, x):
    a, r, o = split(w.astype(float))
    h = np.zeros((len(x), 16))
    for u in x.T:
        h = h @ r.T
        h += u[:, None]*a
        np.maximum(h, 0, out=h)
    return h @ o.T


def center(z):
    return z-z.mean(axis=1, keepdims=True)


def logpart(z):
    m = z.max(axis=1)
    return m + np.log(np.exp(z-m[:, None]).sum(1))


def rows(a, b):
    return np.einsum('ij,ij->i', a, b)


class Contrast:
    def __init__(self, n, z, a, yn, yz):
        self.z = z
        self.yn, self.yz = yn, yz
        self.j = np.arange(len(z))
        self.n, self.ref, self.a = (v.argmax(1) for v in (n, z, a))
        self.p = softmax(z, axis=1)
        self.base = logpart(z)
        self.auc = a-z
        self.alpha = z[self.j, yn]-z[self.j, yz]
        self.zce = self.base-z[self.j, yz]
        self.r = rows(z, z)

    def measure(self, u):
        j, yn, yz = self.j, self.yn, self.yz
        t, v = u[j, yn], u[j, yz]
        gap = t-v
        lp = logpart(u)
        du = u-self.z
        common = rows(self.p, du)
        kl = lp-self.base-common
        linear = common-du[j, yz]
        support = lp-np.logaddexp(t, v)
        binary = np.logaddexp(0, gap)
        c = u.argmax(1)
        strict = (u == u[j, c, None]).sum(1) == 1
        r = rows(u, u)
        scale = np.sqrt(np.divide(self.r, r, out=np.ones_like(r), where=r > 0))
        scaled = u*scale[:, None]
        part = logpart(scaled)
        skl = part-self.base-rows(self.p, scaled-self.z)
        cz, cn = c == yz, c == yn
        a, n, z = self.a, self.n, self.ref
        different, changed = z != n, a != z
        error = z != yz
        old = ~changed
        better = gap < self.alpha
        harm = lp-v > self.zce
        vals = (gap, lp-v, lp-t, cn, cz, np.sign(gap), kl, linear, support, binary,
                cn | cz, r/10, rows(du, du)/10, scale*gap, part-scale*v, skl, ~strict,
                c != z, different & (c == n), different & (c == z),
                different & (c != n) & (c != z), changed & (c == z),
                changed & error & (c == z), changed & different & (c == z), old & (c != z),
                changed & (c == a), changed & (c != a) & (c != z), strict & cn, strict & cz,
                cn & (z != yn), ~cn & (z == yn), cz & error, ~cz & ~error,
                (c != z) & (z == yn) & cz, (c != z) & (z == yz) & cn,
                better, better & harm, harm, changed, different, changed & error,
                different & error, changed & different, changed & different & error,
                rows(self.auc, du)/10, c != n)
        assert len(vals) == len(CRITERIA)
        out = np.array([q.mean() for q in vals])
        np.testing.assert_allclose(out[1], out[8]+out[9], atol=1e-11)
        np.testing.assert_allclose(out[1]-self.zce.mean(), out[6]+out[7], atol=1e-11)
        return out


def collect(m, x, n, z):
    core = {k: center(logits(m[k], x)) for k in 'NZA'}
    score = Contrast(core['N'], core['Z'], core['A'], n, z)
    choices, values = {}, {}
    for k, w in m.items():
        u = core[k] if k in core else center(logits(w, x))
        choices[k] = u.argmax(1)
        values[k] = score.measure(u)
    return values, choices


def predicted(model, fork):
    """Population f, and fork plus static displacement h or k."""
    f = snapshots(model, {a: model['f_'+a] for a in 'NZCS'})
    out = {'f': f}
    w = fork[0].astype(float)
    for name, d, y in (('h', model['d'], model['y_C']),
                       ('k', model['dk'], model['yk']), ('i', model['di'], 0)):
        n = np.broadcast_to(w, d.shape)
        h = snapshots(model, {'N': n, 'Z': w+d})
        h['C'] = h['A']+y
        if name == 'h':
            h['S'] = h['A']+model['y_S']
        out[name] = h
    return out


def predstat(m, fork):
    """Mean effect forecasts on an independent numerical design, before measuring trials."""
    out = {}
    for name, panel_weights in predicted(m, fork).items():
        ix = [s for s in PROBES if s in panel_weights]
        if name == 'f':
            ix.extend(RIVALS)
        w = {s: panel_weights[s][-1] for s in ix}
        val, _ = collect(w, *panel(NUMERICAL, 2*PANEL))
        for k, v in val.items():
            out[name+'_'+k] = v
    return out


def pairs(z, u, predz, predu):
    diff = z != u
    call = predz != predu
    hit = (predz == z) & (predu == u)
    return np.array([a.mean() for a in (diff, call, diff & call, diff & hit, hit, diff & (u == predu),
                                       diff & (z == predz), (~diff) & call)])


def damage_scale(score, du, target):
    slope = rows(score.p, du).mean()
    offset = score.base.mean()+target

    def gap(scale):
        return logpart(score.z+scale*du).mean()-offset-scale*slope

    if target < 1e-14:
        return 0.
    hi = 1.
    while gap(hi) < 0 and hi < 1e6:
        hi *= 2
    return brentq(gap, 0, hi, xtol=1e-10)


def matched(networks, result):
    """Equalize KL in logit space on one panel, measure on the other. No retraining."""
    ref = []
    for s in EVAL:
        x, yn, yz = panel(s)
        n, z, a = (center(logits(networks[k][-1], x)) for k in 'NZA')
        ref.append(Contrast(n, z, a, yn, yz))
    for key in RIVALS:
        shifts = [center(logits(networks[key][-1], panel(s)[0]))-r.z for s, r in zip(EVAL, ref)]
        for i in (0, 1):
            j = 1-i
            target = result[f'a64_A_{j}'][CRITERIA.index('kl')]
            scale = damage_scale(ref[j], shifts[j], target)
            result[f'kl_{key}_{i}'] = np.r_[ref[i].measure(ref[i].z+scale*shifts[i]), scale]


def outcome(seed, m, fork, raw, repeat):
    networks = snapshots(m, weights(raw))
    alt = snapshots(m, weights(repeat))
    pf = predicted(m, fork)
    results = {}
    for t, time in enumerate(OBS):
        names = list(networks) if time == OBS[-1] else list(CORE)
        w = {k: networks[k][t] for k in names}
        if time == OBS[-1]:
            w.update(repair.edits(seed, m, w))
        for i, s in enumerate(EVAL):
            x, yn, yz = panel(s, PANEL if time == OBS[-1] else PANEL//4)
            val, c = collect(w, x, yn, yz)
            for key, v in val.items():
                results[f'a{time}_{key}_{i}'] = v
            if time < OBS[-1]:
                continue
            rep, rp = collect({k: alt[k][t] for k in (*PROBES, 'grad', 'rand')}, x, yn, yz)
            for key, v in rep.items():
                results[f'r{time}_{key}_{i}'] = v
            calls = {}
            for name, subset in {**pf, 'r': alt}.items():
                guesses = (rp if name == 'r' else
                           {k: logits(subset[k][t], x).argmax(1) for k in PROBES if k in subset})
                calls[name] = guesses
                for key in ('A', 'C', 'S', 'N'):
                    if key in guesses:
                        results[f'pair_{key}_{name}_{i}'] = pairs(c['Z'], c[key], guesses['Z'], guesses[key])
                if name == 'f':
                    results[f'pair_A_fork_{i}'] = pairs(c['Z'], c['A'], guesses['Z'],
                                                        logits(fork[0], x).argmax(1))
                    results[f'pair_A_n_{i}'] = pairs(c['Z'], c['A'], guesses['Z'], guesses['N'])
            for key, v in repair.tests(c, calls).items():
                results[f'{key}_{i}'] = v
    matched(networks, results)
    return results


def estimate(seed):
    out = predstat(data('pred', seed), data('fork', seed)['fork'])
    save('guess', seed, **out)
    log('guess', seed, digest(*out.values()))


def score(seed):
    out = outcome(seed, data('pred', seed), data('fork', seed)['fork'],
                  data('trial', seed), data('repeat', seed))
    save('score', seed, **out)
    log('score', seed, digest(*out.values()))


if __name__ == '__main__':
    for seed in range(*map(int, sys.argv[2:])):
        {'guess': estimate, 'score': score}[sys.argv[1]](seed)
