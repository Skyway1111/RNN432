"""Native ARC prefix and immutable branch point."""
import os
from time import process_time
import sys

import numpy as np
import torch

from az import zoo

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def prefix(seed, data, end=4096, early=None):
    state = zoo.training(zoo.initialize(seed))
    stream = torch.Generator().manual_seed(data)
    for t in range(end):
        x = torch.randn((1024,10), generator=stream)
        y = x.sort(dim=1,stable=True).indices[:, -2]
        zoo.update(state, x, y)
        if early is not None and t+1==1024:
            early['early'] = zoo.snapshot(state)
    return zoo.snapshot(state)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        print("torch", torch.__version__, "numpy", np.__version__,
              "cpu", torch.get_num_threads(), torch.get_num_interop_threads(),
              "cuda", repr(os.environ["CUDA_VISIBLE_DEVICES"]))
        t = process_time()
        a = prefix(2117998, 2117999, 32)
        print("smoke", a.shape, np.max(abs(a), axis=1), process_time()-t)
        assert a.shape==(3,432) and np.isfinite(a).all() and np.all(a[2]>=0)
    else:
        from base import write, seed
        for i in map(int,sys.argv[1:]):
            checkpoints = {}
            final = prefix(seed(i,0),seed(i,1),early=checkpoints)
            write("start",i,state=final,**checkpoints)
