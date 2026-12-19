"""Assemble a replayable CPU audit archive. Full GPU acquisition data stay in the private cache."""
from common import *
from score import ARMS,AFTER,TIMES,MORE,measure,panels,trajectories,PAIRS,EXTRA
import sys
import time
import resource

TOTAL = 1280
MOBILE = ['A','F','q','all','raw','elseQ','same','hit','positive','oldMass','otherSource','sameRest','pol']
FIXED = {'names','fields','measures','pairs'}


def load(path,keys=None):
    with np.load(path) as z:
        return {k:z[k] for k in (keys or z.files)}


def write(name,data,publish):
    path = (HERE if publish else CACHE)/(name+'.npz')
    sig = digest(*data.values())
    if path.exists():
        with np.load(path) as z:
            assert list(z)==list(data)
            for k,v in data.items():
                np.testing.assert_array_equal(v,z[k])
    else:
        np.savez_compressed(path,**data)
    print(name,[(k,v.shape) for k,v in data.items()],sig,path.stat().st_size)
    return sig


def collect(stage,n):
    chunks = []
    for first in range(F,F+n,64):
        state = load(CACHE/f'{stage}_{first}.npz')
        score = load(CACHE/f'score_{stage}_{first}.npz')
        np.testing.assert_array_equal(score['x'],state['x'])
        np.testing.assert_array_equal(score['log'],state['log'])
        np.testing.assert_array_equal(score['meta'],score['growth'][:,:,-1])
        np.testing.assert_array_equal(score['names'],score['measures'])
        kw = state['w'][:,:,-1]
        if stage=='release':
            rep = load(CACHE/f'repeat_{first}.npz')
            np.testing.assert_array_equal(score['xp'],rep['x'])
            kw = np.concatenate([kw,rep['w'][:,:,-1]],1)
        data = {k:score[k] for k in ('score','fields','names','pairs','swaps','log','values','meta')}
        data['w'] = kw
        if stage=='prefix':
            data['early'] = state['w'][:,0,0]
            data['mom'] = state['state'][:,0,1:]
        else:
            idx = [list(score['names']).index(s) for s in MOBILE]
            data['growth'] = score['growth'][...,idx]
            if stage=='release':
                data['again'] = score['again'][...,idx]
                data['repeat32'] = rep['w'][:,0,len(TIMES)-1]
        chunks.append(data)
    out = {}
    for key in chunks[0]:
        a = [chunk[key] for chunk in chunks]
        if key in FIXED:
            assert all(np.array_equal(v,a[0]) for v in a)
            out[key] = a[0]
        else:
            out[key] = np.concatenate(a)
            assert np.isfinite(out[key]).all()
    return out




def design():
    pred = load(CACHE/'pred.npz')
    assert digest(*pred.values())=='882b03237bd57b18d2882e0f4604d6f96390c9817d83c3e9c8f9412394ade498'
    near = load(CACHE/'near.npz')
    assert digest(*near.values())=='3cab5f5a95d25d742911f7409f804e1c9f0197c02df6534c92f9e45d0ad071cc'
    old = load(CACHE/'targets.npz')
    assert digest(*old.values())=='5c9db0cbe2c204a3d4baf6e3194d7a43a0e74fe8c471e3d8343cfcaba9f7ba43'
    out = {**pred,'opportunity':near['aux'],'immediate':near['direct']}
    return out


def calibration():
    d = load(CACHE/'devpred.npz')
    prior = load(CACHE/'targets.npz')
    spec = load(CACHE/'archive_813000.npz')
    assert digest(*spec.values())=='46d04e764e526fbeb62e21e9b9329b3f6fa176b5a66e49b43739579678786bc6'
    return {**d,**prior,'state':np.load(CACHE/'original.npy'),'legacy':np.stack([
         np.load(CACHE/f'legacy{i}.npy') for i in (962004,962048,962054)]),
         'w':spec['w'][:,:,-1],'log':spec['log']}


def pack(stage,n):
    out = collect(stage,n)
    if stage=='prefix' and n==TOTAL:
        cut = np.concatenate((out['w'],out['mom']),1)
        assert digest(cut,out['early'])=='a2ba3f70e929a665ec63b6e0d041ad4018e76fe21da774d6c65e02ac281ecefc'
        write('calibration',calibration(),True)
        write('pred',design(),True)
    write(stage if n==TOTAL else 'dev_'+stage,out,n==TOTAL)
    print('max RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    for a in sys.argv[1:]:
        z = a.split(',')
        pack(z[0],int(z[1]) if len(z)>1 else TOTAL)
