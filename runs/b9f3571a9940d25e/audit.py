"""Recount every registered checkpoint-512 sign and choice with native Torch in float64."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch as th
from az.zoo import initialize
from core import CELLS, FIRST, arms, base, keys, setup
from evaluate import load, PANELS, scoring_pairs, SIZES

COLUMNS = ('sall','si','sr','so','c','f','f2','Yy','Zy','Zz','strict','Ytied','Ztied')


def retain(source,path,extra=None):
    data = load(source)
    rows = {f'{d}_{n}_{p}':np.stack([cell[k] for k in COLUMNS])
            for (d,n,t,p),cell in data.items() if t==512}
    if extra is not None:
        rows.update(dict(np.load(extra)))
    np.savez_compressed(path, **rows)


def agree(a,b):
    opposite = (a<0)&(b>0) | (a>0)&(b<0)
    equal = (a==0)|(b==0)
    return 1-(opposite.sum().item()+.5*equal.sum().item())/a.numel()


@th.no_grad()
def recount(root, ref, odd_only=False):
    tests = dict(np.load(ref))
    worst, total, netcount = 0.,0,0
    digest = sha256()
    print('Recount', 'exploratory V/J' if odd_only else 'registered pairs')
    for d,n in CELLS:
        if odd_only and (n!=3 or f'{d}_3_V' not in tests):
            continue
        w = th.from_numpy(np.load(root/f'weights{d}_{n}.npz')['w']).double()
        if not odd_only:
            with np.load(root/f'force{d}_{n}.npz') as f:
                print('force',d,n,int(f['count']),f['g'].shape,sha256(f['g'].tobytes()+f['w0'].tobytes()).hexdigest())
                np.testing.assert_array_equal(w[:,0],f['w0'][:len(w)])
        ix = keys(n)
        extra = {}
        for p,label in (('V','w'),('J','j')):
            if odd_only and f'{d}_3_{p}' in tests:
                extra[p] = th.from_numpy(np.load(root/'odd.npz')[label+str(d)]).double()
                assert len(extra[p])==tests[f'{d}_3_{p}'].shape[2]
        for j,seed in enumerate(PANELS):
            x = th.from_numpy(np.random.default_rng(seed+n).normal(size=(SIZES[512],n)))
            y,z,yr,_,_ = base(x)
            for i,row in enumerate(w):
                assignments = {} if odd_only else scoring_pairs(n,512)
                states = {} if odd_only else {k:row[ix.index((k,512))] for k in arms(n,512)}
                for p,col in extra.items():
                    if i<len(col):
                        assignments[p] = p+'Y',p+'Z'
                        states[p+'Y'],states[p+'Z'] = col[i]
                if not states:
                    continue
                net = initialize(i+FIRST,(d,n)).double()
                assert th.equal(th.nn.utils.parameters_to_vector(net.parameters()),row[0])
                pairs = {}
                for key,state in states.items():
                    th.nn.utils.vector_to_parameters(state,net.parameters())
                    values = net[1](net[0](x[...,None])[0][:,-1])
                    choice = values.argmax(1)
                    top = values.topk(2,dim=1).values
                    strict = top[:,0]>top[:,1]
                    digest.update(choice.numpy().astype('uint8').tobytes())
                    pairs[key] = state-row[0],choice,strict
                    netcount += 1
                for p,(a,b) in assignments.items():
                    aa,ca,sa = pairs[a]
                    bb,cb,sb = pairs[b]
                    same = ca==cb
                    err = ca!=y
                    err2 = err & (ca!=yr)
                    freq = lambda mask: mask.sum().item()/len(mask) if len(mask) else np.nan
                    values = [agree(aa,bb)]
                    values += [agree(t,u) for t,u in zip(aa.split((d,d*d,n*d)),bb.split((d,d*d,n*d)))]
                    values += [freq(a) for a in (same,same[err],same[err2],ca==y,cb==y,cb==z,same&sa&sb,~sa,~sb)]
                    key = f'{d}_{n}_{p}'
                    expected = tests[key][:,j,i]
                    diff = np.abs(np.asarray(values)-expected)
                    if np.nanmax(diff)>1e-12 or not np.array_equal(np.isnan(values),np.isnan(expected)):
                        raise AssertionError((key,j,i,dict(zip(COLUMNS,diff))))
                    worst = max(worst,np.nanmax(diff))
                    total += len(values)
        print('independent Torch FP64 recount',d,n,'models so far',netcount,'values',total,'max abs',worst)
    print('SHA256 choice vectors in recount order',digest.hexdigest())


if __name__ == '__main__':
    setup()
    if sys.argv[1]=='retain':
        retain(*map(Path,sys.argv[2:]))
    else:
        recount(Path(sys.argv[1]),Path(sys.argv[2]))
        recount(Path(sys.argv[1]),Path(sys.argv[2]),True)
