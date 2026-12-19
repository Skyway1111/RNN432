"""Lossless checkpoint packing. Forked prefixes are stored once."""
import re
import sys
from hashlib import sha256
import numpy as np
from spec import A, CACHE, FIRST, FORK, HERE, LIMIT, STOP, TIMES, dates, digest

FROZEN = '54922922cf8965ddbfa9c89c6bafba15d5266e6f72c590040ae930b049a845e5'


def begin(arm):
    return 0 if arm=='N' else TIMES.searchsorted(FORK.get(arm,(None,0))[1])+1


def load(path=HERE):
    archive = np.load(path/'weights.npz')
    weights = {}
    for arm in STOP:
        own = archive[arm]
        if arm=='N':
            weights['N'] = own
        else:
            parent = FORK.get(arm,('N',))[0]
            weights[arm] = np.concatenate([weights[parent][:,:begin(arm)],own],axis=1)
    return weights, archive, np.load(path/'scores.npz')


def verify(path=HERE):
    w,raw,s = load(path)
    seeds = s['seeds']
    n = len(seeds)
    assert 0 < n <= LIMIT and n%4==0 and np.array_equal(seeds,np.arange(FIRST,FIRST+n))
    assert list(s['arms'])==list(STOP) and np.array_equal(s['times'],TIMES) and s['a']==A
    assert digest([raw['field']]) == FROZEN
    assert np.isfinite(raw['peak']).all()
    for arm,arr in w.items():
        assert arr.shape==(n,len(dates(arm)),432) and np.isfinite(arr).all()
    main,repeat = s['scores']
    mask = np.array([(TIMES>=1024)&(TIMES<=stop) for stop in STOP.values()])
    assert np.isfinite(main[:,mask]).all() and np.isnan(main[:,~mask]).all()
    assert np.all(np.isnan(repeat) | np.isfinite(repeat))
    extras = [raw[k] for k in ['peak','distance','probes']]
    for i,seed in enumerate(seeds):
        assert digest([v[i] for v in [*w.values(),*extras]])==s['train_hash'][i]
        assert digest([main[i],repeat[i]])==s['score_hash'][i]
    print('Verified reconstructed checkpoints, probes and scores against each training and scoring hash.',n,'seeds')
    print('Verified all 80 pretraining field forecasts', FROZEN)
    print('Shapes', main.shape,repeat.shape,'all weights finite. Largest |logit| on checkpoint batches',raw['peak'].max())
    d,m,u = raw['distance'].astype(float).transpose(1,0,2)
    assert np.all(d[:,1:]>0) and np.all(m[:,1:]>0)
    print('Matched path max |step error|, max |path sum error|, max relative path sum error',
          abs(d-m).max(),abs((d-m).sum(1)).max(),abs((d-m).sum(1)/d.sum(1)).max())
    print('Mean cumulative distance K, M, before rescaling M',*(r.sum(1).mean() for r in [d,m,u]))
    for name in ['scores.npz','weights.npz']:
        f=path/name
        print(name,f.stat().st_size,'bytes SHA256',sha256(f.read_bytes()).hexdigest())


def pack(n,path):
    from score import FIELDS
    seeds = np.arange(FIRST,FIRST+n)
    forecasts = np.load(CACHE/'forecast.npy')
    assert digest([forecasts])==FROZEN
    rows = []
    scores = []
    train_log = '\n'.join(f.read_text() for f in CACHE.glob('train*.log'))
    score_log = '\n'.join(f.read_text() for f in CACHE.glob('score*.log'))
    train_hash = dict(re.findall(r'seed=(\d+) hash=([a-f0-9]{64})',train_log))
    score_hash = dict(re.findall(r'score (\d+) hash=([a-f0-9]{64})',score_log))
    for seed in seeds:
        train = dict(np.load(CACHE/f'train{seed}.npz'))
        test = np.load(CACHE/f'score{seed}.npy')
        assert digest(train.values())==train_hash[str(seed)]
        assert digest([test])==score_hash[str(seed)]
        rows.append(train)
        scores.append(test)
    values = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    for arm in STOP:
        values[arm] = values[arm][:,begin(arm):]
    np.savez_compressed(path/'weights.npz',**values,field=forecasts)
    np.savez_compressed(path/'scores.npz',scores=np.stack(scores,axis=1),arms=list(STOP),seeds=seeds,
                        fields=FIELDS,times=TIMES,a=A,train_hash=[train_hash[str(s)] for s in seeds],
                        score_hash=[score_hash[str(s)] for s in seeds])
    verify(path)


if __name__=='__main__':
    if len(sys.argv)==1:
        verify()
    else:
        pack(int(sys.argv[1]),CACHE if len(sys.argv)>2 else HERE)
