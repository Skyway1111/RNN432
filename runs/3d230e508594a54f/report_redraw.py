"""Raw start-paired estimates. No selection on the measured direction."""
import numpy as np
from behavior import analyze,changes,columns,stat
from common import CUT,WARM,END,load,cohort,supports,digest
from redraw import TIMES,MODES,POLICIES
from law import coefficients


def local(f,obs):
    print('P1 polar & conditional panels',len(f['seed']),digest(f),digest(obs))
    np.testing.assert_array_equal(f['seed'],obs['seed'])
    print('positive vK,vA,vC minima',f['v'].min(0),'weak active on positive wedge',np.sum(f['active']>0))
    print('order-doubling relative L1 errors',abs(f['error']).mean(0)/abs(f['sigma']).mean(0))
    print('proportional-law max error',abs(f['sigma'][:,1:]-f['sigma'][:,:1]*f['proxy']).max(0))
    print('max independent discrepancy direct fourth vs interaction, residual fourth, residual second, linear')
    print(obs['maxerr'].max(0))
    mc = obs['mc']
    avg = mc.mean(1)
    se = mc.mean(0).std(0,ddof=1)/4
    print('A,C estimates (rows: square covariance, inverse scale covariance, displacement covariance, '
          'correlation change, raw tangent fourth, Event power, Event fourth)')
    print('mean\n',avg.mean(0),'\nconditional MC SE\n',se)
    for site,s in enumerate(['A','C']):
        for name,i,k in [('square',0,'delta'),('inv denom',1,'inv'),('frozen residual fourth',4,'fourth')]:
            predicted = f[k][:,site]
            actual = avg[:,i,site]
            print(s,name,'mean forecast and MC, MC z',predicted.mean(),actual.mean(),
                  (actual.mean()-predicted.mean())/se[i,site])
            stat('MC / forecast '+s+' '+name,actual,predicted)
            print(' forecast-vs-zero per-start MSE ratio',np.mean((actual-predicted)**2)/np.mean(actual**2))
        stat(s+' change in normalized step covariance',avg[:,3,site],precision=10)
        print('per-start change in correlation quantiles',np.quantile(avg[:,3,site],[0,.1,.5,.9,1]))
        print('T frozen residual raw fourth gain, standardized by squared one-step raw power & time, sum b²,b4')
        for length in [1,8,64]:
            b2,b4 = coefficients(length)
            gain = avg[:,4,site]*b4
            print(length,gain.mean(),gain.mean()/(avg[:,5,site]**2).mean()/b2**2,b2,b4)


def contrast(y,name):
    coin,event,zero,full = y[:,:4].T.astype(float)
    for tag,x in [('Coin−Event',coin-event),('Coin−mean(Zero,Full)',coin-.5*(zero+full)),
                  ('Zero−Full',zero-full),('Coin−Zero',coin-zero),('Coin−Full',coin-full),
                  ('mean(Zero,Full)−Event',.5*(zero+full)-event)]:
        a,lo,hi = stat(name+' '+tag,x)
        print('  +/−',np.sum(x>0),np.sum(x<0),'point |d|<.05',abs(a)<.05,'CI inside .06',lo>-.06 and hi<.06)


def crossings(z,y,meta,names):
    for time,at in enumerate([WARM,END]):
        h = z['history'][:,time]
        q = y[:,np.flatnonzero(TIMES==at)[0]]
        print(at,'name, first A<0, return count (>0), repeated entrances, both among first, no first but both, '
              'ever A<0<D, then sole; mean censored first A<0 and first A<0<D')
        for j,name in enumerate(names):
            first = h[:,j,3]>0
            ever = h[:,j,5]>0
            print(name, first.sum(),(h[:,j,4]>0).sum(),(h[:,j,3]>1).sum(), np.sum(first&q[:,j]),
                  np.sum(~first&q[:,j]),ever.sum(),np.sum(ever&~q[:,j]),h[:,j,0].mean(),h[:,j,2].mean())
        for pos in [0,1]:
            for field,title in [(1,'D'),(2,'C')]:
                r = z['first'][:,pos,field]
                for sign in [1,-1]:
                    sel = (r*sign>0)&(h[:,pos,3]>0)
                    print('descriptive',names[pos],title,sign,'events/returned/repeat/both',sel.sum(),
                          (h[sel,pos,4]>0).sum(),(h[sel,pos,3]>1).sum(),q[sel,pos].sum())
        stat('Coin−Event censored first A<0',h[:,0,0]-h[:,1,0])
        stat('Coin−Event repeated A<0',(h[:,0,3]>1).astype(float)-(h[:,1,3]>1))
    w = z['snaps']
    k,p = meta['k'],meta['p']
    j = 1-k
    def get(ix):
        return np.take_along_axis(w,ix[:,None,None,None],axis=3)[...,0]*p[:,None,None]
    print('sign-rule errors over correlated snapshots out of',y.size,
          'A<0',np.sum((get(j)<0)!=y),'A<0<D',np.sum(((get(j)<0)&(get(8+j)>get(6+j)))!=y),
          'B<=0',np.sum(get(k)<=0),'E>=0',np.sum(get(8+k)>=get(6+k)))


def report(z,rep):
    meta = cohort(len(z['seed']))
    np.testing.assert_array_equal(meta['seed'],z['seed'])
    names = MODES if rep==0 else POLICIES[:4]
    print('P1 stream',rep,'n, seeds',len(z['seed']),z['seed'][[0,-1]],digest(z))
    print('rate mean, second, realized event frequency, switch fraction')
    for name,stats in zip(POLICIES,z['dose'].mean(0)):
        print(name,*stats)
    print('mean number of near-label rows per batch',z['count'].mean()/(WARM-CUT))
    print('at cut plus/minus',[(meta['side']==s).sum() for s in [1,-1]],
          'opposed',np.sum(meta['state'][:,0,0]*meta['state'][:,0,1]<0))
    y = supports(z['snaps'])==0
    print('both strict winners by update',names)
    for at,v in zip(TIMES,y.sum(0)):
        print(at,*v)
    for t in (WARM,END):
        ix = np.flatnonzero(TIMES==t)[0]
        a = y[:,ix].astype(float)
        contrast(a,str(t))
        if rep==0:
            for i,j in [(4,1),(5,0),(6,7),(8,9),(8,10),(9,10),(1,10),(0,10)]:
                stat(f'{t} {names[i]}−{names[j]}',a[:,i]-a[:,j])
                print('  +/−',np.sum(a[:,i]>a[:,j]),np.sum(a[:,i]<a[:,j]))
            # Slope normalized to the full Coin−Event dose interval Var L in [0,1/4].
            var = np.array([1.,0.,.5,.5,.25])
            v = var-var.mean()
            stat(f'{t} outcome slope on scaled redraw variance', (a[:,:5]@v)/(v@v))
        pairs = [(0,1),(2,3)]
        stats,q = analyze(z['snaps'][:,ix],pairs)
        np.testing.assert_array_equal(a,stats['both'])
        print(t,'exact')
        columns(stats,names)
        for title in ('acc','acc1','strict','tie','useful','overlap2'):
            arr = stats[title].astype(float)
            stat(f'{t} Coin−Event {title}',arr[:,0]-arr[:,1])
        changes(str(t)+' Coin vs Event',q[:,0])
    warm = y[:,np.flatnonzero(TIMES==WARM)[0]]
    print('warm lost, new by 32768',np.sum(warm&~y[:,-1],0),np.sum(~warm&y[:,-1],0))
    crossings(z,y,meta,names)
    return y[:,:,[0,1,2,3]]


def all_redraw(reps):
    local(load('polar'),load('noise'))
    raw = [load('wedge'+str(i)) for i in range(reps)]
    vals = [report(z,i) for i,z in enumerate(raw)]
    local_motion(raw)
    n = min(map(len,vals))
    y = np.mean([v[:n] for v in vals],0)
    print('same starts, mean within-start before resampling',len(vals),'streams',n,'starts')
    for t in (WARM,END):
        a = y[:,np.flatnonzero(TIMES==t)[0]]
        print(t,'means',a.mean(0))
        contrast(a,str(t)+' pooled')
        if reps>=2:
            ix = np.flatnonzero(TIMES==t)[0]
            x = vals[0][:n,ix].astype(float)-vals[1][:n,ix]
            stat(f'{t} difference of Coin−Event effects across streams',x[:,0]-x[:,1])
            print('independent-future same-arm changes',np.sum(x!=0,0))


def local_motion(zlist):
    """Per-start fourth powers are noisy. Keep weak denominators and all episodes."""
    n = min(len(z['seed']) for z in zlist)
    f = load('polar')
    m = cohort(n)
    k,p = m['k'],m['p']
    a = np.arange(n)
    K = 2+3*k
    w = m['state'][:,0]
    for horizon in (1,8,64):
        t = np.flatnonzero(TIMES==CUT+horizon)[0]
        b2,b4 = coefficients(horizon)
        u = np.stack([z['snaps'][:n,t,:2]-w[:,None] for z in zlist],2)
        self = u[a,:,:,K]
        for h,(j,sgn) in enumerate([(1-k,p),(3+k,np.ones(n))]):
            d = u[a,:,:,j]*sgn[:,None,None]-f['lam'][:n,h,None,None]*self
            second = (d**2).mean(2)
            fourth = (d**4).mean(2)
            forecast = b4*f['fourth'][:n,h]
            print('moving-state raw powers',horizon,'AC'[h], 'Event second/fourth, frozen forecast fourth change',
                  second[:,1].mean(),fourth[:,1].mean(),forecast.mean())
            stat('actual Coin−Event second / mean Event second',second[:,0]-second[:,1],second[:,1])
            stat('actual Coin−Event fourth / frozen contrast',fourth[:,0]-fourth[:,1],forecast)


if __name__=='__main__':
    import sys
    all_redraw(int(sys.argv[1]))
