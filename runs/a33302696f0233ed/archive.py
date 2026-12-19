"""Freeze forecasts independent of outcomes and retain primary arrays for a quick recount."""
import sys
from hashlib import sha256

import numpy as np

from base import COUNT, START, data, digest, path, ROOT, save

SEEDS = range(START, START+COUNT)
FROZEN = ('fork', 'pred', 'guess')
OUTCOMES = ('trial', 'repeat')
ARCHIVE = ROOT/'primary.npz'
KEYS = ('N', 'Z', 'C', 'S', 'P', 'J', 'grad', 'rand', 'mag', 'B')


def load(kind, seeds=SEEDS):
    rows = [data(kind, seed) for seed in seeds]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def fingerprint(kind, seeds=SEEDS):
    ip = sha256()
    for seed in seeds:
        d = data(kind, seed)
        for k in sorted(d):
            a = np.ascontiguousarray(d[k])
            ip.update(f'{seed}:{k}:{a.dtype}:{a.shape}'.encode())
            ip.update(a)
    return ip.hexdigest()


def primary(seeds=SEEDS):
    b = load('fork', seeds)
    m = load('pred', seeds)
    raw = load('trial', seeds)
    out = dict(seed=np.array(seeds), **b, g=m['g'].mean(1), O=m['M_O'], L=m['M_L'],
               release=m['S_S'], d=m['d'][:, -1], y=m['y_C'][:, -1])
    out.update({k: raw[k][:, -1] for k in KEYS})
    out.update({k: m[k][:, -1] for k in ('f_N', 'f_Z', 'f_C', 'f_S')})
    return out


def check(stage):
    current = {kind: fingerprint(kind) for kind in stage}
    for kind, value in current.items():
        print(kind, value)
    if ARCHIVE.exists():
        with np.load(ARCHIVE) as saved:
            for kind, value in current.items():
                assert value == saved['hash_'+kind].item(), kind
        print('digests match archive')
    return current


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'restore':
        with np.load(ARCHIVE) as src:
            for seed, fork, state in zip(src['seed'], src['fork'], src['rg']):
                if path('fork', seed).exists():
                    known = data('fork', seed)
                    np.testing.assert_array_equal(fork, known['fork'])
                    np.testing.assert_array_equal(state, known['rg'])
                else:
                    save('fork', seed, fork=fork, rg=state)
        check(('fork',))
    elif mode == 'freeze':
        check(FROZEN)
        from score import CRITERIA
        guesses = load('guess')
        metrics = ('alpha', 'ceZ', 'accN', 'accZ', 'kl', 'chg')
        print('numerical design Δ', *metrics)
        for arm, values in guesses.items():
            contrast = values-guesses[arm[0]+'_Z']
            print(arm, *(f'{contrast[:, CRITERIA.index(k)].mean():.7f}' for k in metrics))
    elif mode == 'snapshot':
        hashes = check(FROZEN+OUTCOMES)
        rows = primary()
        print('primary', digest(*rows.values()))
        if ARCHIVE.exists():
            with np.load(ARCHIVE) as old:
                for k in rows:
                    np.testing.assert_array_equal(rows[k], old[k])
        else:
            np.savez_compressed(ARCHIVE, **rows, **{'hash_'+k: v for k, v in hashes.items()})
    else:
        raise ValueError(mode)
