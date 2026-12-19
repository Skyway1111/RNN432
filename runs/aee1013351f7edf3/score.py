"""Convert frozen weights to per-seed metrics. Keep panels common within each contrast."""
from functools import lru_cache
from hashlib import sha256
import sys
import time

import numpy as np

from exchange import CACHE, CUT, END, KEYS, ROOT, SEED
from forecast import LATE, STOPS
from panel import Evaluation


def collect(count, auxiliary=0):
    src = []
    for s in range(SEED, SEED+count):
        with np.load(CACHE / f'train{s}.npz') as raw:
            src.append(dict(raw))
        np.testing.assert_array_equal(src[-1]['post'], np.load(CACHE / f'suffix{s}.npy'))
    whole = {k: np.stack([a[k] for a in src]) for k in src[0]}
    whole['forecast'] = np.load(CACHE/'forecast.npy')[:count]
    whole['seeds'] = np.arange(SEED, SEED+count)
    whole['keys'] = np.asarray([a+str(t) for a,t in KEYS])
    if auxiliary:
        whole['hard'] = np.stack([np.load(CACHE / f'hard{s}.npy') for s in range(SEED, SEED+auxiliary)])
    assert len(whole['weights']) == len(whole['forecast']) == count
    assert whole['weights'].shape[1:] == (len(KEYS), 432)
    assert np.array_equal(whole['weights'][:, KEYS.index(('E', CUT))], whole['state'][:, 0])
    print('Frozen forecast prefix SHA256', sha256(whole['forecast'].tobytes()).hexdigest(), flush=True)
    print('weights SHA256', sha256(whole['weights'].tobytes()).hexdigest(), flush=True)
    np.savez_compressed(ROOT/'weights.npz', **whole)


@lru_cache(maxsize=3)
def panel(n, offset):
    return Evaluation.make(n, offset)


def rows(raw):
    for i, (arm, t) in enumerate(KEYS):
        if t:
            yield arm, t, raw['weights'][:, i]
    for t in STOPS:
        for j, arm in enumerate('NEX'):
            yield 'f'+arm, t, raw['forecast'][:, 1+STOPS.index(t), j]
    for t in LATE:
        for j, arm in enumerate('UEV'):
            yield 'f'+arm, CUT+t, raw['post'][:, 1+LATE.index(t), j]
    if 'hard' in raw:
        for k, t in enumerate((512, 4096)):
            for j, arm in enumerate('ZW'):
                yield arm, t, raw['hard'][:, k, j]


def score(raw):
    start = time.process_time()
    out = {}
    for offset in (0,10):
        choices = {}
        for arm, t, weights in rows(raw):
            if offset and t not in (CUT, END):
                continue
            extra = t in (CUT, END)
            n = 16384 if extra else 4096
            fixed = extra or t in (4096, 8192, 12288) or t>CUT
            p = panel(n, offset)
            stats, selected = zip(*(p.score(w.astype(float), extra=extra, fixed=fixed) for w in weights))
            for name in stats[0]:
                out[f'{arm}.{t}.{offset}.{name}'] = np.asarray([s[name] for s in stats])
            choices[arm, t] = np.asarray(selected, dtype='int8')
        for (arm, t), y in choices.items():
            for a in ('N', 'E', 'X', 'U', 'V'):
                if (a, t) in choices and a != arm:
                    ref = choices[a, t][:len(y)]
                    out[f'{arm}.{t}.{offset}.match{a}'] = (y==ref).mean(1)
        print('panel', offset, 'scores', len(out), 'CPU', time.process_time()-start, flush=True)
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'pack':
        collect(*map(int, sys.argv[2:]))
    elif sys.argv[1] in ('score', 'repeat'):
        with np.load(ROOT/'weights.npz') as x:
            values = score(dict(x))
        path = ROOT/'metrics.npz'
        if sys.argv[1] == 'score':
            np.savez_compressed(path, **values)
        else:
            with np.load(path) as prior:
                assert set(values) == set(prior)
                for k, val in values.items():
                    np.testing.assert_allclose(val, prior[k], atol=1e-10, rtol=1e-12)
            print('Score replay checked', len(values))
    else:
        raise ValueError(sys.argv[1])
