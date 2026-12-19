"""Preserve acquisition order and exact snapshots independent of job partition."""
from pathlib import Path
import sys
import numpy as np
from trial import AGES, HERE, digest


def read(name):
    with np.load(name) as f:
        return dict(f)


def pack(windows,check):
    assert windows[0]==0 and windows[-1]==160 and np.all(np.diff(windows)>0)
    for age in AGES:
        blocks=[]
        for m,n in zip(windows,windows[1:]):
            b=read(HERE/'.cache'/f'{age}_{m}_{n}.npz')
            assert len(b['w'])==n-m
            print('chunk',age,m,n,digest(b))
            blocks.append(b)
        assert all(np.array_equal(b['names'],blocks[0]['names']) for b in blocks)
        result={k:(blocks[0][k] if k=='names' else np.concatenate([b[k] for b in blocks]))
                for k in blocks[0]}
        fn=HERE/f'raw{age}.npz'
        if check:
            assert digest(result)==digest(read(fn))
        else:
            np.savez(fn,**result)
        print('acquired',age,digest(result),flush=True)


if __name__=='__main__':
    pack(list(map(int,sys.argv[2:])),sys.argv[1]=='check')
