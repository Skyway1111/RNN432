"""Read the same-state Z,H,I suffix, including the adjacent lower-gap control."""
from pathlib import Path
import sys

import numpy as np

import report
from cases import panels
from core import ROOT, setup
from score import batch
from suffix import ARMS, POST


def compare(a):
    for test, order in [('g','ZIH'), ('r','HZI')]:
        top, mid, bottom = order
        for k, j in ((top, mid), (mid, bottom), (top, bottom)):
            limit = .02 if test=='g' and (k,j)==('Z','H') else 0
            report.summary(f'{test} {k}-{j}', a[k+'.'+test]-a[j+'.'+test], '>', limit)
        for suffix in ('.raw','.norm','.plus','.minus','.allplus','.allminus'):
            report.summary(f'{test}{suffix} {top}-{bottom}',
                           a[top+'.'+test+suffix]-a[bottom+'.'+test+suffix])
        for key, sign in [('a',1), ('ce',-1)]:
            p, q = top+'.'+key, bottom+'.'+key
            did = sign*(a[p+top]-a[p+bottom]+a[q+bottom]-a[q+top])
            report.summary(f'{test} {p} and {q} own advantage', did, '>', 0)


def run(folder):
    z = np.load(folder/'suffix.npz')
    w = z['w'].astype(float)
    count, horizon = w.shape[:2]
    print('EXPLORATORY forks at 12288. Starts 929010 to', 929009+count, 'ZHI', w.shape)
    print('exact fractions flipped Z-H, H-I, I-Z', z['diff'].mean(0)/POST[horizon-1]/1024)
    report.draws = np.random.default_rng(929400).integers(count, size=(20000, count))
    for offset in (0,20):
        print('panel offset', offset, 'r uses PCG64 929710 + offset, varying R only')
        large = panels(10, 16384, offset, True)
        small = panels(10, 4096, offset, True)
        fields = 'aN aZ aH aI q g g.raw g.plus g.minus r r.raw r.plus r.minus'.split()
        print('steps arm', *fields)
        for j, t in enumerate(POST[:horizon]):
            if offset and t<4096:
                continue
            a = {}
            for k, arm in enumerate(ARMS):
                batch(w[:, j, k], large if t>=4096 else small, arm, a)
                print(t, arm, *(f'{a[arm+"."+m].mean():.6f}' for m in fields))
            if t>=4096:
                compare(a)


if __name__ == '__main__':
    setup()
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
