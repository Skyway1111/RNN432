"""Exploratory factorial. At both amplitudes reorder just the first 4096 rates."""
import sys

import numpy as np

from train import CACHE, GRID, RATES, WARM, Trainer, cost, setup
from forecast import TIMES, EARLY


def reordered():
    perm = np.searchsorted(RATES[0], RATES[3])
    r = RATES[:2].copy()
    r[:, :4096] = r[:, perm[perm < 4096]]
    np.testing.assert_array_equal(np.sort(r[:, :4096]), RATES[:2, :4096])
    np.testing.assert_array_equal(r[:, 4096:], RATES[:2, 4096:])
    np.testing.assert_array_equal(r[1, :4096], 4*r[0, :4096])
    return r


if __name__ == '__main__':
    rates = reordered()
    if sys.argv[1] == 'check':
        print('Both first 4096 LR multisets exact. Rest unchanged. Amplitudes 1x and 4x.')
        raise SystemExit
    first = int(sys.argv[1])
    setup()
    trainer = Trainer(.001)
    for seed in range(first, first+16):
        a, x = trainer.run(seed, rates[0], WARM)
        b, y = trainer.run(seed, rates[1], WARM)
        np.testing.assert_array_equal(x, y)
        with np.load(CACHE/f'{seed}.npz') as raw:
            np.testing.assert_array_equal(a[0], raw['w0'][0])
            if seed == first:
                baseline, z = trainer.run(seed, RATES[0], WARM)
                np.testing.assert_array_equal(z, x)
                np.testing.assert_array_equal(baseline, raw['w0'])
        np.save(CACHE/f'cycle{seed}.npy', np.stack([a,b])[:, np.r_[EARLY, TIMES]//GRID])
    print(f'First 4096 permuted, seeds {first}..{first+15}. Block-first ARC and data probes exact.')
    cost()
