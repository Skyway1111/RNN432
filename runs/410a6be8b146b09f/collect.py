"""Freeze the population forecasts before training, compact trajectories, and replay."""
import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from az import zoo
from forecast import predict
import train

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'.cache'
SEED = 1650000
N = 64
SECOND = 1651000
LATE = 48
FORECAST = {'P':8192, 'Q':8192, 'H-':2048, **dict.fromkeys('LDNZ',1024)}
HORIZON = {**dict.fromkeys(train.BASE, 8192), **dict.fromkeys(train.REPEAT, 2048),
           **dict.fromkeys(train.EDIT, 1024), **dict.fromkeys(('G+', 'G-', 'H-'), 2048)}
WIDE = dict.fromkeys('PQLDNZ', 4096)
SHAPES = {'main':(4,3), 'wide':(16,3), 'long':(16,10)}


def job(name, i, alternate=False):
    if name == 'forecast':
        p = zoo.flat(zoo.initialize(SEED+i, SHAPES['main']))
        return predict(p, FORECAST)
    main = name == 'main'
    packed = (not main or i>=22) != alternate
    h = HORIZON if main else WIDE
    if main and i>=LATE:
        h = dict(h,P=16384,Q=16384)
    return train.run((SEED if main else SECOND)+i, SHAPES[name], h, packed=packed)


def digest(a):
    return sha256(b''.join(np.ascontiguousarray(a[k]).tobytes() for k in sorted(a))).hexdigest()


def load(name):
    with np.load(ROOT/(name+'.npz')) as f:
        return {k:f[k] for k in f.files}


def path(name, i):
    return CACHE/f'{name}{i}.npz'


def combine(name, total):
    rows = []
    for i in range(total):
        with np.load(path(name, i)) as f:
            rows.append({k:f[k] for k in f.files})
    if name=='main' and total>LATE:
        suffix = {k:np.stack([r[k] for r in rows[LATE:]]) for k in 'PQ'}
        np.savez_compressed(ROOT/'late.npz',**suffix)
        print('late',total-LATE,'array sha256',digest(suffix))
        for r in rows[LATE:]:
            for k in 'PQ':
                r[k] = r[k][:len(rows[0][k])]
    out = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(ROOT/(name+'.npz'), **out)
    print(name, total, 'sorted array bytes sha256', digest(out))
    print('arrays', {k:v.shape for k,v in out.items()})


def replay(name, i):
    truth = {k:v[i] for k,v in load(name).items()}
    if name=='main' and i>=LATE:
        truth.update({k:v[i-LATE] for k,v in load('late').items()})
    x = job(name, i, alternate=True)
    assert set(x) == set(truth)
    for k in truth:
        np.testing.assert_array_equal(x[k], truth[k])
    print(name, 'exact replay index',i,'arrays',len(x),'hash',digest(x),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=['forecast', *SHAPES])
    parser.add_argument('action', choices=['run','join','replay'])
    parser.add_argument('i', type=int)
    parser.add_argument('stop', type=int, nargs='?')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CACHE.mkdir(exist_ok=True)
    if args.action == 'replay':
        replay(args.name, args.i)
    elif args.action == 'join':
        combine(args.name, args.i)
    else:
        for i in range(args.i, args.stop):
            t = time.process_time()
            v = job(args.name, i)
            np.savez(path(args.name,i), **v)
            print('done', args.name, i, 'CPU', round(time.process_time()-t, 3), flush=True)


if __name__ == '__main__':
    main()
