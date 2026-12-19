"""Identical ordinary prefixes, paired supervision interventions and Gaussian batches."""
from copy import deepcopy
from time import process_time
import sys

import numpy as np
import torch

from az import zoo
from az.field import unpack
from triples import SAVE, digest, groups, measure, normal

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def train(seed, stream, stops, edits):
    states = {'N':zoo.training(zoo.initialize(seed))}
    rng = torch.Generator().manual_seed(stream)
    rows = {}
    start = process_time()
    for k in range(1, stops[-1]+1):
        x = torch.randn((1024,10), generator=rng)
        y = x.sort(dim=1, stable=True).indices[:, -2]
        zoo.update(states['N'], x, y)
        if len(states)>1:
            terms = torch.from_numpy(groups(x.numpy())).float()
            p = torch.zeros_like(x).scatter_(1,y[:,None],1.)
            for tag, edit in edits.items():
                target = edit(p,terms)
                zoo.update(states[tag],x,target)
        if k in stops:
            for tag,s in states.items():
                rows[f'{tag}{k}'] = a = zoo.snapshot(s)
                assert np.isfinite(a).all()
                print('train', seed, stream, tag, k, digest(a[0]), digest(a[1:]),
                      'max', np.max(abs(a[0])), 'cpu', round(process_time()-start,3))
        if k==1024:
            states.update({tag:deepcopy(states['N']) for tag in edits})
    return rows


def basic():
    return {'D9':lambda y,t:y-t[:,0], 'D10':lambda y,t:y-t[:,1]}


def pilot(i, tiny):
    seed = 1937100+i
    rows = train(seed,1937200+i, (1024,1056) if tiny else (1024,2048,3072,4096), basic())
    np.savez(SAVE/f'd{i}.npz', **rows)
    x = normal(1937300, 32768 if tiny else 65536)
    t = groups(x,True)
    for key,s in rows.items():
        w = unpack(s[0],16,10)
        print('measure', seed, key, ' '.join(f'{v:.6f}' for v in measure(w,x,t)))


if __name__=='__main__':
    for idx in sys.argv[2:]:
        pilot(int(idx), sys.argv[1]=='tiny')
