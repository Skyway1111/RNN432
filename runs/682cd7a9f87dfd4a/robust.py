"""Sensitivity to shared random streams and simultaneous uncertainty on P3."""
import numpy as np
from report import Table,Draws,load,line,show
from spec import *


def family():
    a = load('active')
    first = Table(a,ARMS,Draws(len(a['scores'])))
    b,o,e,h = first.y,first.o,first.e,first.h
    names = ['b N-U','b V-A','b sign-U','b other-U','e U-N','open U-N','open A-V','H N-U','H V-A']
    cols = np.stack([b['N']-b['U'],b['V']-b['A'],b['sign']-b['U'],b['other']-b['U'],
                     e['U']-e['N'],o['U']-o['N'],o['A']-o['V'],h['N']-h['U'],h['V']-h['A']],1)
    print('P3 supplementary family. Pointwise percentile and simultaneous max-absolute standardized bootstrap.')
    for group in (1,8,32):
        units = cols.reshape(-1,group,cols.shape[1]).mean(1)
        draws = first.boot if group==1 else Draws(len(units))
        estimate = units.mean(0)
        replicates = draws.means(units)
        scale = replicates.std(0)
        if np.any(scale<=0):
            print('degenerate cluster',group)
            continue
        z = np.quantile(np.max(np.abs(replicates-estimate)/scale,1),.95)
        print('block',group,'groups',len(units),'multiplier',z)
        for i,name in enumerate(names):
            line(name,estimate[i],replicates[:,i],detail='family '+show(estimate[i]+np.array([-1,1])*z*scale[i]))
    print('P3 beta clipping, selector, overshoot, uniform/median comparisons')
    for left,right in [('N','U'),('V','A'),('sign','U'),('other','U'),('B','A'),('CEs','CEh')]:
        r = first.field('beta')
        diff = r[left]-r[right]
        print(left,right,'raw median, 5/95%, range',np.quantile(diff,[.5,.05,.95,0,1]))
        for lim in [(0,1),(-.5,1.5),(-2,3),(-np.inf,np.inf)]:
            v = r[left].clip(*lim)-r[right].clip(*lim)
            first.trial(left+'−'+right+' '+str(lim),v)
        assigned = first.field('selected')
        keep = (assigned[left]>0)&(assigned[right]>0)
        print('both still selected (descriptive only)',keep.sum(),'b diff',np.mean((b[left]-b[right])[keep]))
    print('first logged beta>.75 at two successive snapshots; no interpolation. Denominator all starts.')
    print('arm',*ACTIVE[:-1],'never')
    for name,v in zip(ARMS,a['history'].transpose(1,0,2)):
        good = v>.75
        sustained = good[:,:-1]&good[:,1:]
        counts = np.bincount(np.column_stack((sustained,np.ones(len(v),bool))).argmax(1),minlength=len(ACTIVE))
        print(name,*counts)




def controls():
    print('\nDescriptive site specificity. Fixed physical sites at 8192. No exclusions.')
    sites = np.load(HERE/'cut.npz')['sites']
    pref = np.load(HERE/'cut.npz')['state'][:,0,0]
    b0 = -np.take_along_axis(pref,16+17*sites,axis=1)
    active = dict(np.load(HERE/'active.npz'))
    tab = Table(active,ARMS,Draws(len(sites)))
    neg = b0[:,0]>0
    print('Rjj already negative, not yet negative',neg.sum(),(~neg).sum())
    print('arm, new negative, lost negative, runner-up beta min p05 median p95 max, count abs>5, >10, >30, max abs seed')
    for name in 'N A U V sign other CEh CEs CEsign CEother'.split():
        b = tab.field('beta')[name]
        w = active['w'][:,ARMS.index(name)]
        other = -w[np.arange(len(w)),16+17*sites[:,1]]
        print(name,(~neg&(b>0)).sum(),(neg&(b<=0)).sum(),show(np.quantile(other,[0,.05,.5,.95,1])),
              *[(abs(other)>t).sum() for t in (5,10,30)],FIRST+abs(other).argmax())
    for group in [True,False]:
        keep = neg==group
        print('pre-existing inhibition',group,keep.sum())
        for a,b in [('N','U'),('V','A'),('N','CEh')]:
            for field in ['b','beta','e','openH','accH']:
                data = tab.field(field)
                d = (data[a]-data[b])[keep]
                print(field,a,b,d.mean(),np.median(d),(d>0).sum(),(d==0).sum())
    for name,source in [('other','U'),('sign','U'),('CEother','CEh'),('CEsign','CEh')]:
        # Actual gradients and realized v vary, even when edit norms agree exactly.
        log = active['log']
        a,b = (log[:,ARMS.index(k)] for k in (name,source))
        np.testing.assert_array_equal(a[:,5:7],b[:,5:7])
        print(name,source,'paired absdelta, absdelta/sqrt(v) live and source',
              show(np.array([a[:,5].mean(),a[:,13].mean(),b[:,13].mean()])/(STOP-CUT)))
        h = tab.h[name]-tab.h[source]
        s = tab.s[name]-tab.s[source]
        ordinary = tab.i[name]-tab.i[source]
        for field,d in [('H',h),('S',s),('iid',ordinary),('H−iid',h-ordinary),('H−S',h-s)]:
            tab.trial(name+' minus '+source+' '+field,d)
    for arm in ('N','U','V','A','other','CEh','CEs','A+read'):
        a = tab.field('a')[arm]
        print('threshold slope sensitivity',arm,'n |a_j| <.01, n nonpositive',np.sum(abs(a)<.01),np.sum(a<=0),
              'median direct, other, total',
              show(np.array([np.median(tab.field(f)[arm]) for f in ['slopeSelf','slopeOther','slope']])))


if __name__=='__main__':
    family()
    controls()
