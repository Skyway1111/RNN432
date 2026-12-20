from pathlib import Path
import sys
import summarize as sm
from summarize import *
import risk_tables
import follow
import orbit_tables


def independent():
    d=load('replicate')
    print('\nMaximum discrepancies in independent recalculation of all 390 primary models')
    for k in ['p','total','within','hvar','cov']:
        print(k,np.nanmax(abs(d[k])))
    a=load('projection')
    def calc(v):
        ori=1-v['A']/v['fresh']
        check=v['shared']/v['variance']
        return {'original':ori,'Householder':check,'difference':check-ori}
    x={**d,'A':a['A'],'fresh':a['fresh']}
    band('Information ceiling by direct orthogonal redraw and independently by reflection',
         calc({k:means(v)[1:] for k,v in x.items()}),calc({k:bootstrap(v) for k,v in x.items()}))


def ages():
    rr=rows('ages')
    headers=next(rr)
    m=np.array(list(rr),float)
    print('\nAll 60 public checkpoints, 0 or number of examples. One direction per base, descriptive.')
    print('age           sigma     acc   within/total   oracle    fixed     sign  ceiling   light2')
    for age in np.unique(m[:,1]):
        for s in range(3):
            t=m[(m[:,1]==age)&(m[:,2]==s)]
            assert len(t)==5
            _,_,_,acc,total,v,vh,c,vs,cs,q,l,_,_=t.mean(0)
            print(f'{int(age):11d}   {SCALES[s]:.3f} {acc:8.5f} {v/total:10.5f}',*(f'{x:8.5f}' for x in (c*c/(vh*v),(2*c-vh)/v,cs*cs/(vs*v),q/v,l/v)))
    print('flat and tied anchors',m[:,-2:].sum(0))


if __name__=='__main__':
    sm.ROOT=DIR/sys.argv[1]
    primary()
    follow.bound_report()
    projection()
    independent()
    follow.gate_report()
    follow.scalar_report()
    risk_tables.cond_table()
    risk_tables.budget_table()
    orbit_tables.main()
    orbit_tables.fresh()
    ages()
