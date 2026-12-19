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


if __name__=='__main__':
    family()
