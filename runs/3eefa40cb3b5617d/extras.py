"""Pointwise uncertainty for secondary checks, paired by model."""
import sys
import numpy as np
from finite import NAMES as BANDS
from pairs import CONTROLS, NAMES as PAIRS, TEST
from report import boot, estimates, load


def intervals(rows, seed):
    levels, samples = estimates(list(rows.values()), boot('AB',seed))
    print('pointwise paired 95% stratified start intervals')
    for k,v,(lo,hi) in zip(rows,levels,np.quantile(samples,[.025,.975],axis=0).T):
        print(f'{k:43} {v: .7f} [{lo: .7f},{hi: .7f}]')


def pairs(group):
    a = load('pairs',group)
    print('pairs',group,'starts',len(a['ids']),'q/i/J',TEST)
    assert np.all(a['cut'].sum(1)==2)
    assert not (a['pairs'][:,0]*a['pairs'][:,1]).any()
    np.testing.assert_array_equal(a['scores'][:,:,:,3:].sum(-1),a['scores'][:,:,:,1])
    rows = {}
    for k in (0,1):
        v = a['scores'][:,k]
        den = np.c_[np.tile(TEST,(len(v),1)),a['hist'][:,k]]
        print('unseen inputs on',('calibration pairs','withheld pairs')[k],
              'Y I J last1 last2 last3')
        for arm, rates in zip(PAIRS,v.sum(0)/den.sum(0)):
            print(f'{arm:20}',rates[:6].round(6))
        if k == 1:
            for x,y in [('P','W'),('rank','W'),('occupancy','W'),('lookup','W'),('tied','W'),
                        ('P','lookup'),('occupancy','lookup'),('P','occupancy'),('P','rank')]:
                for l, name in enumerate(('Y','I','J','last1','last2','last3')):
                    rows[f'unseen {x}-{y} {name}'] = v[:,PAIRS.index(x),l]-v[:,PAIRS.index(y),l],den[:,l]
            for arm in CONTROLS:
                for l, name in enumerate(('Y','I')):
                    ids = [PAIRS.index(f'{arm}_{suffix}') for suffix in ('Pmin','Rmin','sign')]
                    rows[f'unseen P-{arm} matched RMS {name}'] = v[:,ids[0],l]-v[:,ids[1],l],den[:,l]
                    rows[f'unseen P-{arm} matched abs {name}'] = v[:,1,l]-v[:,ids[2],l],den[:,l]
    if group=='AB':
        change = a['scores'][:,1]-a['scores'][:,0]
        for arm in ('P','occupancy','lookup','rank','phase','tied'):
            for l,name in enumerate(('Y','I')):
                rows[f'{arm} change in lift, unseen - seen {name}'] = change[:,PAIRS.index(arm),l]-change[:,0,l],den[:,l]
        intervals(rows,5509011)


def finite(group):
    a = load('finite',group)
    print('finite',group,'starts',len(a['ids']),'on vs additive winner mismatches 95, 12',a['mismatch'].sum(0))
    q,i,j,g,h = a['measure'].T
    den = np.stack((q,i,j,g,g,q,q,q,h),1)
    print('totals q/i/j/G/last3',a['measure'].sum(0),'bonus medians',np.median(a['bonus'],axis=0))
    print('arm        Y         I         J        Ghit        Gsame    Dchanged      Ygain      Yloss     last3')
    for arm,c in zip(BANDS,a['counts'].sum(0)):
        vals = np.divide(c,den.sum(0),out=np.full(len(c),np.nan),where=den.sum(0)>0)
        print(f'{arm:10}',*(f'{v:9.6f}' for v in vals))
    print('raw D differences by arm',a['counts'][:,:,5].sum(0))
    if group!='AB':
        return
    rows = {}
    for arm,ref in ([(n,'W') for n in BANDS[1:]]+
                    [('on','guard95'),('on12','12'),('guard95','bonusLast'),('offset12','bonusLast')]):
        delta = a['counts'][:,BANDS.index(arm)]-a['counts'][:,BANDS.index(ref)]
        for k,name in enumerate(('Y','I','J','Ghit')):
            rows[f'{arm}-{ref} {name}'] = delta[:,k],den[:,k]
    intervals(rows,5509012)


if __name__=='__main__':
    fun = {'pairs':pairs,'finite':finite}[sys.argv[1]]
    for group in sys.argv[2:] or ('A','B','C','AB'):
        fun(group)
