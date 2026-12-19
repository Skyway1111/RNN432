"""Repeat the two main teachers on fresh Gaussian batches without changing initialization."""
import sys
import time

import numpy as np
import torch as th
from exchange import CACHE, CUT, KEYS, ROOT, SEED
from fit import BATCH, fork, labels, params, setup, state, step
from panel import Evaluation


def train(seed, stop):
    n = state(seed)
    e, x = fork(n), fork(n)
    rng = th.Generator().manual_seed(seed+3000000)
    rows = []
    for i in range(stop):
        u = th.randn(BATCH,10,generator=rng)
        y = labels(u,None,post=True)
        if i < 512:
            step(n,i,u,y['N'])
        step(e,i,u,y['E'])
        step(x,i,u,y['V'])
        if i==511:
            rows.append(params(n))
    return np.stack([*rows,params(e),params(x)])


def report():
    from report import agreement
    with np.load(ROOT/'weights.npz') as raw:
        full = raw['weights'].astype(float)
    with np.load(ROOT/'repeat.npz') as raw:
        repeat = raw['weights'].astype(float)
    p0, p1 = Evaluation.make(4096), Evaluation.make(16384)
    print('Same starts, independent training batches +3000000')
    print('seed N/Nalt sign, choice, N/E sign, choice at 512, primary and alternate X−E D,P at 16384')
    for j,(n,e,x) in enumerate(repeat):
        ws = full[j]
        orig = ws[KEYS.index(('N',512))]
        c = p0.score(orig, fixed=False)[1]
        rates = []
        for w in [n,ws[KEYS.index(('E',512))]]:
            rates += [agreement((orig-ws[0])[None],(w-ws[0])[None])[0], (p0.score(w, fixed=False)[1]==c).mean()]
        for pair in [(ws[KEYS.index(('E',CUT))],ws[KEYS.index(('X',CUT))]),(e,x)]:
            a,b = [p1.score(w)[0] for w in pair]
            rates.extend([b['D']-a['D'],b['P']-a['P']])
        print(SEED+j,*(f'{q:.6f}' for q in rates))


if __name__ == '__main__':
    setup()
    if sys.argv[1]=='audit':
        report()
    elif sys.argv[1]=='smoke':
        assert np.isfinite(train(0,512)).all()
    else:
        count = int(sys.argv[1])
        start = time.process_time()
        out = []
        for s in range(SEED,SEED+count):
            out.append(train(s,CUT))
            print('alternate',s,'CPU cumulative',time.process_time()-start,flush=True)
        np.savez_compressed(ROOT/'repeat.npz',weights=np.stack(out))
