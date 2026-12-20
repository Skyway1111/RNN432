"""Unselected stress panels. Use the same trainer with one CPU thread."""
import sys
import numpy as np
import torch as th
from train import train,Path

th.set_num_threads(1)
PANELS={'extra':[(4,8,65536,100,4),(5,4,16384,200,4)],
        'scale':[(6,4,16384,400,2),(5,8,65536,300,4)]}
group=sys.argv[1]
for n,d,steps,offset,count in PANELS[group]:
    w=train(n,d,count,steps,offset)
    dest=Path(__file__).parent/f'{group}{n}.npy'
    if dest.exists():np.testing.assert_array_equal(np.load(dest),w)
    else:np.save(dest,w)
