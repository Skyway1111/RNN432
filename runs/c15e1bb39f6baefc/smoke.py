"""Dry run of the statistical pipeline on archive checkpoints only."""
import time

import numpy as np
import torch as th

from az.field import pack
from az.zoo import checkpoint
from audit import audit
from core import C, WIDTH, keys, times, setup
from score import evaluate


def dry():
    folder = C/'smoke'
    folder.mkdir(exist_ok=True)
    for n, d in WIDTH.items():
        ref = np.array([[pack(checkpoint(i, t, (d, n))) for t in (0, 2**20, 2**22, 2**24)]
                        for i in (0, 1)])
        rng = np.random.default_rng(0)
        fake = ref[:, [2 if k == "Z" else 1 for k, _ in keys(n)]].copy()
        fake[:, 0] = ref[:, 0]
        np.savez(folder/f'actual{n}.npz', w=fake)
        np.savez(folder/f'future{n}.npz', w=ref[:, np.repeat([[1],[3]], len(times(n)), 1)],
                 initial=rng.normal(size=(2, 2, ref.shape[-1])))
        t = time.process_time()
        for offset in (0, 20):
            out = evaluate(n, folder, offset)
            np.savez_compressed(folder/f'scores{n}_{offset}.npz', **out)
            print('archive smoke', n, offset, len(out), time.process_time()-t)
            audit(n, folder, offset, first=0)
        if n==10:
            post = np.repeat(ref[:, None, 1:], 5, axis=1)
            np.savez(folder/'suffix.npz', w=post, diff=np.zeros((2,3)))


if __name__ == '__main__':
    setup()
    th.set_grad_enabled(False)
    dry()
