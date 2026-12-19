"""Independent stock-model and unbatched optimizer replays for the size comparison."""
from copy import deepcopy

import numpy as np
import torch

from az import zoo
from collect import SECOND, load
import signs
from train import GRID, rng


def verify(name,d,n):
    truth = load(name)
    net = zoo.initialize(SECOND,(d,n))
    states = [zoo.training(deepcopy(net)) for _ in range(2)]
    if name=='matched':
        for _,_,scheduler in states:
            scheduler.base_lrs[0] = .01
    gen = rng(SECOND+1000000)
    for t in range(1,4097):
        x = torch.randn(1024,n,generator=gen)
        y = signs.batch(x)
        for k,state in zip('PQ',states):
            zoo.update(state,x,y[k])
            if t in GRID:
                np.testing.assert_array_equal(zoo.flat(state[0]),truth[k][0,GRID.index(t)])
    print('stock first-seed replay, both P,Q exact to 4096',name,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    verify('wide',16,3)
    verify('long',16,10)
    verify('matched',4,3)
