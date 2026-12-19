"""Auditable output from the frozen predictions and the saved FP32 checkpoints."""
import argparse
import platform

import numpy as np
import scipy
import torch

from collect import LATE, N, SEED, SECOND, SHAPES, HORIZON, WIDE, digest, load
import edges
import exact
import harmonic
import panels
import posteriors
import shuffle
from stats import Boot
import third
import target
from train import GRID


def read(name):
    f = load(name)
    print('file, initializations, SHA256 of sorted contiguous arrays:',name,
          len(next(iter(f.values()))),digest(f),flush=True)
    return {k:x.astype(float,copy=False) for k,x in f.items()}


def header():
    print('triple-teachers run 410a6be8b146b09f base 12589df8ec2d48407501fb41aa80daacd79ed244')
    print('Forecast freeze 7adada7; supplemental shuffle forecast 8d82e69; CPU update packing 0903aed')
    print('versions Python, Torch, NumPy, SciPy',platform.python_version(),torch.__version__,
          np.__version__,scipy.__version__)
    print('CPU FP32 ARC bias-free ReLU, iid N(0,1), B1024. AdamW .9 .999 wd .001 eps 1e-8')
    print('lr=.04/sqrt(d) min(t/16384,1) max(.01^(2t/2^20),.01) starting t=0')
    print('P/Q parity of 3 signs; N/Z of top 2; L/D of largest; U/V complementary coin, scored on P/Q.')
    print('H+ = P, H- assigns Q to R only; G sends P to R through sign-switching final gates, Q otherwise.')
    print('S shuffles G masks within receiver/active/P/Q. M randomizes G contrast sign per batch.')
    print('Minus interchanges R labels. Other gradients P throughout. Pr/Qr independent repeats.')
    print('CPU Torch seeds',SEED,'through',SEED+N-1,'grid',GRID,'primary horizons',HORIZON)
    print('seed offsets in millions: batches 1, UV 2, repeats 3, S 4, M 5. No outcome exclusions.')
    print('Sobol 1650200+block, 16 absolute triples x6 positions x8 signs, 8 updates, 16 past 4096;')
    print('initial normalized step 1652200 with 1024 triples. Antithetic geometry n=3, 48 triangles.')
    print('Pointwise paired 95% percentile intervals PCG64 1650100 resample starts 20000 times.')
    print('PCG64 sign orbits 1650110/111, 4096 x 8; iid 1650120/121 x 16384; common panels.')
    print('Argmax ties first, q ties 0, weight sign agreement ties .5; strict tests reject ties.')
    print('Intervals conditional on shared forecast & evaluation grids. No multiplicity adjustment.')


def primary():
    a,f = read('main'),read('forecast')
    for k,x in a.items():
        assert x.shape==(N,GRID.index(HORIZON[k])+1,32)
        np.testing.assert_array_equal(x[:,0],f['P'][:,0])
    b = Boot(N)
    edges.effects(a,f,b)
    ex = exact.report(a,f,b)
    b.recap()
    return a,f,b,ex


def short_models():
    a,f,b,ex = primary()
    shuffle.report(a,f,read('shuffle'),b)
    target.report(a,read("targets"),read("edited"),b)
    posteriors.report()
    third.report()
    harmonic.report(f['P'][:,0],[edges.delta(a,'PQ',t) for t in (32,128,512)],b)
    times = [(1024,('P','Q','H-','G+','G-','S+','S-','M+','M-')),
             (4096,'PQLDNZ'),(8192,'PQLDNZUV')]
    panels.report(a,SHAPES['main'],times,b,exact=ex)
    late = read('late')
    for k in 'PQ':
        np.testing.assert_array_equal(late[k][:,:a[k].shape[1]],a[k][LATE:])
    lb = Boot(N-LATE)
    end = exact.values(late)
    print('Late continuation, main starts',SEED+LATE,'through',SEED+N-1)
    def late_stats(t):
        q,alpha,own,opp,_ = exact.effect(end,t,'PQ').T
        acc = (end['P'][:,GRID.index(t),2]+end['Q'][:,GRID.index(t),3])/2
        return q,alpha,own-opp,acc
    for t in GRID[GRID.index(8192):]:
        print('late exact P/Q t, signed q, margin, gap, accuracy',t,
              *np.round(np.mean(late_stats(t),1),7))
    for name,x,y in zip(('q','margin','gap','accuracy'),late_stats(16384),late_stats(8192)):
        lb.line('exact warmup '+name,x)
        lb.line('change from 8192 '+name,x-y)
    panels.report(late,SHAPES['main'],[(16384,'PQ')],lb,exact=end)


def cross():
    for name in ('wide','long'):
        data = read(name)
        count = len(data['P'])
        print('Crossed size initializations',SECOND,'through',SECOND+count-1,'horizons',WIDE)
        panels.report(data,SHAPES[name],[(512,'PQLDNZ'),(4096,'PQLDNZ')],Boot(count))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--primary',action='store_true')
    parser.add_argument('--short',action='store_true')
    parser.add_argument('--cross',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.cross:
        header()
    if args.primary:
        primary()
    else:
        if not args.cross:
            short_models()
        if not args.short:
            cross()
