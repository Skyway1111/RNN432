"""Keep all registered scores, plus FP32 snapshots for the timing grid and decisions."""
import sys
from hashlib import sha256

import numpy as np
from crossover import EXTRA, HARD, STEPS
from measure import FIELDS
from spec import ARMS, CACHE, FIRST, HERE, SPLIT, SWITCH, TIMES

GRID = np.arange(4096, SWITCH+1, 4096)
POST = SWITCH + np.array([256, 4096, 8192, 16384, SWITCH])


def archive(count, length=None, hard_length=None):
    seeds = np.arange(FIRST, FIRST+count)
    raw = np.stack([np.load(CACHE / f'{seed}.npy') for seed in seeds])
    scores = np.stack([np.load(CACHE / f'score{seed}.npy') for seed in seeds], axis=1)
    assert np.isfinite(raw).all() and np.array_equal(raw[:,3,:SPLIT+1], raw[:,1,:SPLIT+1])
    assert np.array_equal(scores[:,:,3,:SPLIT+1], scores[:,:,1,:SPLIT+1], equal_nan=True)
    weights = dict(pre=raw[:,:3,np.searchsorted(TIMES,GRID)], post=raw[:,:,np.searchsorted(TIMES,POST)])
    out = dict(scores=scores, fields=FIELDS, seeds=seeds, times=TIMES, arms=ARMS)
    if length:
        steps = STEPS[STEPS<=length]
        cross = np.stack([np.load(CACHE / f'cross{seed}.npy') for seed in seeds])
        assert cross.shape == (count,3,3,len(steps),len(FIELDS))
        assert np.isfinite(cross).all()
        for i, step in enumerate(steps):
            t = np.searchsorted(TIMES, SWITCH+step)
            available = np.isfinite(scores[0,0,0,t])
            for a,b,k in [(0,0,0), (1,0,1), (2,0,2), (1,1,3)]:
                np.testing.assert_allclose(cross[:,a,b,i][:,available], scores[0,:,k,t][:,available], atol=1e-13)
        weights['extra'] = np.stack([np.load(CACHE / f'extra{seed}.npy')[:,-1] for seed in seeds])
        out.update(cross=cross, steps=steps, extra_arms=EXTRA)
    if hard_length:
        steps = STEPS[(STEPS>=4096) & (STEPS<=hard_length)]
        hard = np.stack([np.load(CACHE / f'hard{seed}.npy') for seed in seeds])
        assert hard.shape == (count,2,2,len(steps),len(FIELDS)) and np.isfinite(hard).all()
        weights['sample'] = np.stack([np.load(CACHE / f'sample{seed}.npy')[:,-1] for seed in seeds])
        out.update(hard=hard, hard_steps=steps, sample_arms=HARD)
    for filename, data in [('scores.npz', out), ('weights.npz', weights)]:
        path = HERE / filename
        np.savez_compressed(path, **data)
        print(f'{filename} bytes={path.stat().st_size} sha256={sha256(path.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    archive(*map(int,sys.argv[1:]))
