"""Archive replayable state and checksums, including the complete per-start acquisition record."""
import sys

import numpy as np

from forecast import ARMS,HORIZONS
from score import FIELDS,SAVED
from spec import CACHE,FIRST,HERE,KEYS,NORMS,SOURCES,digest

COUNT = 58


def acquisition():
    history = []
    for path in sorted(CACHE.glob('*.log')):
        history.append(path.read_text())
    return '\n'.join(history)


def gather(n):
    rows = []
    reports = acquisition()
    checks = []
    for seed in range(FIRST,FIRST+n):
        with np.load(CACHE/f'train{seed}.npz') as z, np.load(CACHE/f'forecast{seed}.npz') as f:
            data,estimate = dict(z),dict(f)
        values = np.load(CACHE/f'score{seed}.npy')
        signatures = [digest(data.values()),digest(estimate.values()),digest((values,))]
        assert all(sig in reports for sig in signatures),seed
        estimate['forces'] = estimate.pop('fields')
        rows.append({**data,**estimate,'score':values})
        checks.append(signatures)
    return dict(seeds=np.arange(FIRST,FIRST+n),checks=np.array(checks),
                **{k:np.stack([r[k] for r in rows]) for k in rows[0]},
                fields=FIELDS,saved=np.array(SAVED),sources=SOURCES,norms=NORMS,
                forecasts=list(ARMS),horizons=HORIZONS)


def verify(z):
    np.testing.assert_array_equal(z['saved'],np.array(SAVED))
    for name,cols in zip(('fields','norms','sources','forecasts','horizons'),
                         (FIELDS,NORMS,SOURCES,list(ARMS),HORIZONS),strict=True):
        np.testing.assert_array_equal(z[name],cols)
    n = len(z['seeds'])
    np.testing.assert_array_equal(z['seeds'],np.arange(FIRST,FIRST+n))
    assert z['w'].shape==(n,len(KEYS),432)
    assert z['score'].shape==(n,2,len(SAVED),len(FIELDS))
    for i in range(n):
        for sig,keys in zip(z['checks'][i],('src prex w log g x','forces dx pred','score'),strict=True):
            assert sig==digest(z[k][i] for k in keys.split()),(i,keys)
    print('All acquisition hashes exact',n,'paired starts, sizes',z['w'].shape,z['score'].shape)
    print('Raw training, forecast and score digest lists SHA256',digest((z['checks'],)))


def load():
    with np.load(HERE/'data.npz') as z:
        result = dict(z)
    verify(result)
    return result


if __name__=='__main__':
    if sys.argv[1:2]==['verify']:
        load()
    else:
        n = int(sys.argv[1]) if len(sys.argv)>1 else COUNT
        data = gather(n)
        verify(data)
        if n==COUNT:
            np.savez_compressed(HERE/'data.npz',**data)
            load()
