"""Selective removal of terminal nonlinear vs transmitted triple teaching."""
from copy import deepcopy
from time import process_time
import sys

import numpy as np
import torch

from az import zoo
from triples import COUNT, LATE, digest, groups, file

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

TAGS = ('N','D9','D10','L9','V9','L10','R')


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
    repeat = torch.Generator().manual_seed(stream+1000)
    rows = {}
    for k in range(1,end+1):
        x = torch.randn((1024,10), generator=rng)
        y = x.sort(dim=1, stable=True).indices[:, -2]
        zoo.update(states['N'],x,y)
        if k>1024:
            t = torch.from_numpy(groups(x.numpy())).float()
            p = torch.zeros_like(x).scatter_(1,y[:,None],1.)
            for tag in tags[1:]:
                if k>4096 and tag[0]!='D':
                    continue
                if tag=='R':
                    v = torch.randn((1024,10),generator=repeat)
                    zoo.update(states[tag],v,v.sort(dim=1,stable=True).indices[:,-2])
                elif tag.startswith('D'):
                    zoo.update(states[tag],x,p-t[:,int(tag[1:])-9])
                else:
                    split_update(states[tag],x,p,t,tag)
        if k in (1024,2048,3072,4096,6144,8192,end):
            for tag,s in states.items():
                if k>4096 and tag[0] not in ('N','D'):
                    continue
                rows[f'{tag}{k}'] = a = zoo.snapshot(s)
                assert np.isfinite(a).all()
                print('train', seed, stream, tag, k, digest(a[0]), digest(a[1:]),
                      'max', np.max(abs(a[0])), 'cpu', round(process_time()-start,3))
        if k==1024:
            states.update({tag:deepcopy(states['N']) for tag in tags[1:]})
    return rows



def main(indices):
    print('Torch',torch.__version__,'threads',torch.get_num_threads(),torch.get_num_interop_threads())
    for i in indices:
        rows = train_split(1920000+i,1921000+i,8192 if i<LATE else 4096)
        np.savez(file(i),**rows)


if __name__=='__main__':
    main(map(int,sys.argv[1:]) if len(sys.argv)>1 else range(COUNT))
