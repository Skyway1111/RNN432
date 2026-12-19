"""Selective removal of terminal nonlinear vs transmitted triple teaching."""
from copy import deepcopy
from time import process_time
import sys

import numpy as np
import torch

from az import zoo
from az.field import unpack
from train import basic
from triples import SAVE, digest, groups, measure, normal

TAGS = ('N','D9','D10','L9','V9','L10')


def split_update(state,x,y,t,tag):
    net,opt,schedule = state
    opt.zero_grad(set_to_none=True)
    states,h = net[0](x[...,None])
    j = int(tag[1:])-9
    l = t[:,j]
    pre = states[:,-2]@net[0].weight_hh_l0.T+x[:,9:]*net[0].weight_ih_l0.T
    lin = (net[1](pre)*l).sum()/len(x)/2
    loss = torch.nn.functional.cross_entropy(net[1](h[0]),y-l if tag[0]=='V' else y)
    (loss-lin if tag[0]=='V' else loss+lin).backward()
    opt.step()
    schedule.step()


def train_split(seed,stream,end,tags=TAGS):
    start = process_time()
    states = {'N':zoo.training(zoo.initialize(seed))}
    rng = torch.Generator().manual_seed(stream)
    rows = {}
    for k in range(1,end+1):
        x = torch.randn((1024,10), generator=rng)
        y = x.sort(dim=1, stable=True).indices[:, -2]
        zoo.update(states['N'],x,y)
        if k>1024:
            t = torch.from_numpy(groups(x.numpy())).float()
            p = torch.zeros_like(x).scatter_(1,y[:,None],1.)
            for tag in tags[1:]:
                if tag.startswith('D'):
                    zoo.update(states[tag],x,p-t[:,int(tag[1:])-9])
                else:
                    split_update(states[tag],x,p,t,tag)
        if k in (1024,2048,3072,4096,6144,8192,end):
            for tag,s in states.items():
                rows[f'{tag}{k}'] = a = zoo.snapshot(s)
                assert np.isfinite(a).all()
                print('train', seed, stream, tag, k, digest(a[0]), digest(a[1:]),
                      'max', np.max(abs(a[0])), 'cpu', round(process_time()-start,3))
        if k==1024:
            states.update({tag:deepcopy(states['N']) for tag in tags[1:]})
    return rows


def pilot(i,end):
    seed = 1937100+i
    rows = train_split(seed,1937200+i,end)
    np.savez(SAVE/f'split{i}.npz',**rows)
    with np.load(SAVE/f'd{i}.npz') as base:
        for k in base:
            if k in rows:
                np.testing.assert_array_equal(base[k],rows[k])
    x = normal(1937300, 65536)
    t = groups(x,True)
    for key,s in rows.items():
        w = unpack(s[0],16,10)
        print('measure', seed, key, ' '.join(f'{v:.6f}' for v in measure(w,x,t)))


if __name__=='__main__':
    for i in sys.argv[2:]:
        pilot(int(i),int(sys.argv[1]))
