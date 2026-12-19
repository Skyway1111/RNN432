"""Read only the states and forecasts frozen at 8192."""
import sys
from time import monotonic
import numpy as np

from analytic import FIELDS,quadrature,stats,panels,freeze
from blocks import cat
from resample import Draws
from spec import *


def inspect(stage='cache'):
    if stage=='cache':
        src = cat('pre',512)
        cut = cat('forecast',512)
    else:
        f = np.load(HERE/'cut.npz')
        src = {k:f[k] for k in ('state','x','w')}
        cut = {k:f[k] for k in ('sites','terms','row','col','forecast')}
    xs = src['state'][:,0]
    np.testing.assert_array_equal(xs[:,0],src['w'][:,0,-1])
    print('frozen state + forecasts',digest(xs),digest(*cut.values()))
    print('no positive, exactly one positive a', *((np.sum(xs[:,0,:16]>0,1)==k).sum() for k in (0,1)))
    assert np.all((xs[:,0,:16]>0).any(1))
    rebuilt = freeze(xs)
    for key in cut:
        np.testing.assert_array_equal(cut[key],rebuilt[key])
    p = np.random.default_rng(TEST+50).normal(size=(64,9))
    residual = [quadrature(w,p) for w in xs[:,0]]
    print('independent quadrature 512 states x 64 additional prefixes x 6 x 16 adjoints max',max(residual))
    assert max(residual)<1e-10
    boot = Draws(len(xs))
    def effect(name,x):
        print(name,'mean interval median pos',x.mean(),np.quantile(boot.means(x),[.025,.975]),np.median(x),(x>0).sum())
    v = dict(zip(FIELDS,cut['forecast'].T))
    for name in ['beta','dA','dB','dC','dA_earlier','dAall','dA64','dA64_curve','veto']:
        effect(name,v[name])
    for name,c in zip(['AH','AL','BH','BL','DH','DL'],cut['terms'].transpose(1,0,2)):
        effect(name,c[:,-1])
    effect('H CE',v['ce64']/v['gain'])
    effect('A veto on j',v['dA_veto64']/v['gain'])
    print('threshold selector comes from',np.bincount(cut['sites'][:,0],minlength=16))
    print('C decomposition worst error',abs(cut['terms'][:,:,-1].sum(1)-v['dC']).max())
    print('no suffix weights used')


if __name__=='__main__':
    inspect(sys.argv[1])
