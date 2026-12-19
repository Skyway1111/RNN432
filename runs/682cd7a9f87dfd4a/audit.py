"""Check archive shape, all detector sites, dose, optimizer replay and provenance."""
from pathlib import Path
import sys
import numpy as np

from blocks import MAP
from score import FID,PAIR
from spec import *


def check(stage,n=None):
    s = np.load(HERE/'cut.npz')['sites']
    with np.load(HERE/f'{stage}.npz') as f:
        w,obs = f['w'],f['scores']
        if n is None:
            n = len(w)
        arms = MAP[stage]
        assert w.shape==(n,len(arms),432) and obs.shape==(n,len(arms),len(FID))
        for k in f.files:
            assert np.isfinite(f[k]).all(),(stage,k)
        assert (obs[:,:,FID.index('j')]==s[:n,:1]).all()
        beta = -w[np.arange(n)[:,None],np.arange(len(arms)),16+17*s[:n,:1]]
        np.testing.assert_array_equal(beta,f['history'][:,:,-1])
        np.testing.assert_array_equal(beta,obs[:,:,FID.index('beta')])
        np.testing.assert_array_equal(beta.clip(-.5,1.5),obs[:,:,FID.index('b')])
        for tag,suffix in [('accH','H'),('accS','S'),('acc','I')]:
            hits = obs[:,:,FID.index(tag)]
            repair = obs[:,:,FID.index('repair'+suffix)]
            loss = obs[:,:,FID.index('damage'+suffix)]
            change = obs[:,:,FID.index('d'+suffix)]
            np.testing.assert_array_equal(hits-hits[:,:1],repair-loss)
            assert (change>=repair+loss).all()
        if 'log' in f:
            for source,tgt in [('U','sign'),('U','other'),('CEh','CEsign'),('CEh','CEother')]:
                if tgt in arms:
                    old = f['log'][:,arms.index(source),5:7]
                    np.testing.assert_array_equal(f['log'][:,arms.index(tgt),5:7],old)
        if 'graft' in f:
            g = f['graft']
            assert g.shape==(n,4,6,len(PAIR))
            np.testing.assert_array_equal(g[:,:,:,0]-g[:,:,:1,0],g[:,:,:,10]-g[:,:,:,9])
            np.testing.assert_array_equal(g[:,:,:,1]-g[:,:,:1,1],g[:,:,:,12]-g[:,:,:,11])
    print(stage,n,'complete locations, edit energy, paired gain/loss identities, archive finite')


def identical(src):
    assert {f.name for f in HERE.glob('*.npz')}=={f.name for f in Path(src).glob('*.npz')}
    for f in sorted(HERE.glob('*.npz')):
        with np.load(f) as a, np.load(Path(src)/f.name) as b:
            assert sorted(a.files)==sorted(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key],err_msg=f'{f.name} {key}')
            print('exact',f.name)
    for filename in ('intervals.npy','cross_scores.npy','recovery.npy','early_scores.npy','offsite.npy','agreement.npy'):
        np.testing.assert_array_equal(np.load(HERE/filename),np.load(Path(src)/filename))
        print('exact',filename)


if __name__=='__main__':
    if len(sys.argv)>1:
        identical(sys.argv[1])
    else:
        for stage in MAP:
            check(stage,512 if stage!='repeat' else None)
