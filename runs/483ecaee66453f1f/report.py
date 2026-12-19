"""Recompute pointwise estimates and comparisons from saved outcome arrays."""
import sys
import numpy as np

from behavior import dose_report,intervention,late,order_confidence,transfer
from model import A,B,C,D,E,K,L,J,T0,WARM,WORK,ROOT
from natural import forecasts,causes
from stats import decision,quantile
from study import digest,load


def main(root):
    files=['screen','forecast','blindpred','trial','blind']
    packs=[load(root/(name+'.npz')) for name in files]
    s,pr,bp,v,u=packs
    np.set_printoptions(precision=6,suppress=True,linewidth=180)
    for name,pack in zip(files,packs):
        print(name,pack['seed'].size,digest(pack))
    take=s['take']
    a={k:x[take] for k,x in s.items()}
    for pack in (pr,v):
        assert np.array_equal(pack['seed'],a['seed'])
    print('Screen trained, U, aligned at 1536, A crossed before selection, timeout, selected')
    for name,mask in [('all prefixed',np.ones(len(take),bool)),('U',s['blind']),('prescreen',~s['blind'])]:
        st=s['stop'][mask]
        print(name,mask.sum(),s['blind'][mask].sum(),(st!=0).sum(),((st<0)&(st!=-15849)).sum(),
              (st==-15849).sum(),(st>0).sum())
    print('S raw seed range',a['seed'][0],a['seed'][-1],'late R',sum(a['late']),'p positive',
          (a['p']==1).sum(),'weak0',(a['j']==0).sum())
    for i,name in enumerate(('cut','late','separation','dose','AR','AO','CR','CO','thresholdR',
                             'thresholdO','coastR','coastO')):
        quantile('selector '+name,a['info'][:,i])
    for i,name in enumerate(('A','B','C','K','L','J','D','E')):
        quantile('observed cut '+name,a['z'][:,0,i])
    print('Paired 95% percentile intervals across starts, PCG64 2056999, 20000 draws. Fixed forecasts and rivals.')
    score=decision(v['nw'],a['p'])
    forecasts(a,pr,v,score)
    causes(a,pr,v,score)
    timed=intervention(a,v,score)
    transfer(s,u,bp,a,v,score,timed)
    late(v,a)
    order_confidence(a,v,pr)
    dose_report(a,v)


if __name__=='__main__':
    main(WORK if '--pilot' in sys.argv else ROOT)
