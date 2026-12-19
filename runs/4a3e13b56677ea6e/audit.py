"""CPU-only independent recount from the paired 4096-update weights."""
from pathlib import Path
import sys

import numpy as np
import torch as th

from az.model import W, logits
from experiments.common import order_stat_means

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'paired.npy'


def audit(n):
    with np.load(ROOT / 'scores.npz') as obs:
        seeds = obs['seeds']
        t = list(obs['t']).index(4096)
        expected = obs['primary'][:, :2, t, :3]
    if '--pack' in sys.argv:
        rows = []
        for seed in seeds:
            with np.load(ROOT / '.cache' / f'{seed}.npz') as fits:
                rows.append([fits[k][t] for k in ('w0', 'w1')])
        np.save(WEIGHTS, np.array(rows))
    models = np.load(WEIGHTS)
    assert models.shape == (64, 2, 432) and models.dtype == np.float32
    print('paired.npy: seeds 43200..43263, ARC/fast, flattened Wi/Wh/Wo after 4096 steps.')
    x = th.randn((65536, 10), generator=th.Generator().manual_seed(302156), dtype=th.float64)
    positions = x.argsort()
    label = positions[:, -2]
    fixed = th.tensor(order_stat_means()).flip(0)[positions.argsort()]
    inputs = th.cat([x, fixed, x - 2*x.mean(1, keepdim=True)])
    for i, pair in enumerate(models[:n]):
        ws = [W(w[:16], w[16:272].reshape(16,16), w[272:].reshape(10,16)) for w in pair]
        decisions = th.cat([logits(ws, v.expand(2, -1, -1)).argmax(2) for v in inputs.split(8192)], 1)
        a, b, c = decisions.chunk(3, dim=1)
        scores = th.stack([a==label, b==label, a!=c], -1).double().mean(1)
        np.testing.assert_array_equal(scores.numpy(), expected[i])
    print(f'CPU az.model.logits: all {n} pairs times three metrics exact on 65536 primary examples.')


if __name__ == '__main__':
    audit(1 if '--check' in sys.argv else 64)
