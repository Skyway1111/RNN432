"""Exploratory checks within overlap at cut and among comparable receivers of one sender."""
from study import *
from risk import NAMES,path
from scipy.optimize import linear_sum_assignment
from common import digest
from score import ARMS


def overlap(d,limit):
    x = d.pred['x'][:,[NAMES.index(k) for k in ('a','all','pol','acc','gain')]]
    x = (x-x.mean(0))/x.std(0)
    diff = x[d.high,None]-x[d.other][None]
    M = np.max(abs(diff),-1)
    cost = np.where(M<=limit,(diff**2).sum(-1),1.e6)
    rows,cols = linear_sum_assignment(cost)
    good = M[rows,cols]<=limit
    a,c = d.high[rows[good]],d.other[cols[good]]
    print('Caliper',limit,'n',len(a),'pair digest',digest(a,c))
    if not len(a):
        return
    print('Residual standardized differences A Qall pol acc gain',*(x[a]-x[c]).mean(0).round(5))
    pred = d.pred['yhat'][:,-1,5]
    print('Mean predicted risk difference',np.mean(pred[a]-pred[c]))
    y = d.current
    more = d.late
    all_x = np.log1p(more.data['again'][:,0,-1,MOBILE.index('A')])
    metrics = {'N Y32':y('N','Y'),'X Y32':all_x,'N Y64':more('N','Y'),'X Y64':more('X','Y'),
               'S−R Y32':y.pair('SR','Y'),'S−R qlog32':y.pair('SR','qlog'),
               'S−R V32':y.pair('SR','V'),'S−R six32':y.pair('SR','six'),'S−R acc32':y.pair('SR','acc')}
    Draw(len(a)).rows({k:v[a]-v[c] for k,v in metrics.items()})


def matrix(w,sites):
    return np.stack([path(row)[:,ix[0]] for row,ix in zip(w,sites)])


def within(d):
    s = d.pred['sites']
    h = d.pred['edge']
    a = d.base.slot('N')[:,:16]
    y = d.current
    v = d.late
    z = np.log1p(h[:,:,0])
    np.testing.assert_allclose(np.log1p(matrix(d.base.slot('N'),s)),z,atol=1.e-12)
    states = {'N32':y.slot('N'),'X32':v.data['repeat32'],'N64':v.slot('N'),'X64':v.slot('X'),
              'R32':y.slot('R'),'S32':y.slot('S'),'C32':y.slot('C'),'B32':y.slot('B')}
    growth = {k:np.log1p(matrix(w,s))-z for k,w in states.items()}
    for label,idx in [('z',3),('r',2),('net',4)]:
        for limit in (.15,.05):
            for selected in ([False,True] if limit==.15 else [False]):
                i,j = np.triu_indices(16,1)
                eligible = (i!=s[:,0:1])&(j!=s[:,0:1])&(a[:,i]*a[:,j]>0)
                if selected:
                    chosen = (s[:,1:4,None]==np.arange(16)).any(1)
                    eligible &= chosen[:,i]&chosen[:,j]
                def diff(x):
                    return x[:,i]-x[:,j]
                p = h[:,:,idx]
                eligible &= (abs(diff(z))<=limit)&(abs(diff(h[:,:,1]))<=limit)&(abs(diff(p))>1.e-12)
                pos = np.where(eligible,abs(diff(p)),-np.inf).argmax(1)
                rows = np.flatnonzero(eligible.any(1))
                print('Within-start',label,'caliper',limit,'only selected pairs',selected,'n',len(rows))
                if not len(rows):
                    continue
                ids = pos[rows]
                sign = np.sign(diff(p)[rows,ids])
                def contrast(x):
                    return (x[rows,i[ids]]-x[rows,j[ids]])*sign
                info = {'pressure':contrast(p),'pre log Q':contrast(z),'pre relative':contrast(h[:,:,1]),
                        'pre receiver readout share':contrast(h[:,:,5]),'pre raw':contrast(h[:,:,7])}
                obs = {k:contrast(x) for k,x in growth.items()}
                print('Pair selection digest',digest(rows,ids,sign),'positive input pairs',np.sum(a[rows,i[ids]]>0))
                stats = {**info,**obs,'N32 win':.5+.5*np.sign(obs['N32']),'X32 win':.5+.5*np.sign(obs['X32'])}
                if selected:
                    stats['differential S−R'] = obs['S32']-obs['R32']
                    stats['differential C−B'] = obs['C32']-obs['B32']
                elif limit==.15:
                    stats['replicate N−X'] = obs['N32']-obs['X32']
                Draw(len(rows)).rows(stats)


if __name__=='__main__':
    d = Study()
    for limit in (.35,.2,.5):
        overlap(d,limit)
    within(d)
