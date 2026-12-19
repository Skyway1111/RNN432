"""Pulse predictions, behavior and path-specific controls."""
import numpy as np

from behavior import stat, analyze, changes, columns
from common import WARM, END, digest, load, take, supports, rates
from pulse import TIMES, CONTRAST, ORDER, sites, signed_inputs
from experiment import onset, SIZE, EVAL, SHIFT, MODES, SCALES


def delta(y):
    return (y==0)@CONTRAST


def measure(label,x):
    point = stat(label,x)
    print('  positive zero negative',sum(x>0),sum(x==0),sum(x<0))
    return point


def endpoints(f,z,t,details=True):
    k = np.flatnonzero(TIMES==t)[0]
    w = z['snaps'][:,k]
    pairs = [(0,1),(3,2),(0,2),(3,1)]
    s,q = analyze(w,pairs)
    print('pulse distribution at',t)
    columns(s,[*ORDER,'ordinary'])
    y = s['side'][:,:4]
    if t==WARM:
        np.testing.assert_array_equal(y,z['grid'][:,-1])
    u = delta(y)
    d = f['delta']
    sel = d!=0
    measure('Same−Cross both',u)
    for name in ('acc','acc1','strict','wrongstrict','tie','useful','same_both','overlap2'):
        stat('Same−Cross '+name,s[name][:,:4].astype(float)@CONTRAST)
    measure('signed effect where forecast nonzero',np.sign(d[sel])*u[sel])
    stat('marked, signed gain in strict correct',
         np.sign(d[sel])*(s['strict'][sel,:4]@CONTRAST))
    stat('marked, signed first-index accuracy gain',np.sign(d[sel])*(s['acc'][sel,:4]@CONTRAST))
    for title,mask in [('nonconflict',~f['conflict']),('all conflicts',f['conflict']),
                       ('aligned conflicts',f['conflict']&f['aligned']),
                       ('opposing conflicts',f['conflict']&~f['aligned']),
                       ('expected Same wins',d>0),('expected Cross wins',d<0),('no predicted difference',d==0)]:
        stat(' Same−Cross '+title,u[mask])
    c,a = f['conflict'],f['aligned']
    b = (c&a).astype(float)
    r = (c&~a).astype(float)
    from behavior import bootstrap,interval
    denom = np.column_stack([b,r])
    draws = bootstrap(len(c))@denom
    if (denom.sum(0)>0).all():
        keep = np.min(draws,axis=1)>0
        diff = (bootstrap(len(c))@(-u[:,None]*denom))[keep]/draws[keep]
        print('aligned−opposed gain for Cross',u[c&~a].mean()-u[c&a].mean(),interval(diff[:,0]-diff[:,1]))
    print('Same both by assignments, Cross, untouched',s['both'].mean(0))
    if details:
        changes('Same vs Cross held input unit',q[:,:2].mean(1))
        changes('Same vs Cross held readout unit',q[:,2:].mean(1))
    return y


def forecast(f,z,t):
    y = supports(z['snaps'][:,np.flatnonzero(TIMES==t)[0],:4])
    p = f['grid'][:,-1]
    u,d = delta(y),f['delta']
    sel = d!=0
    np.testing.assert_array_equal(delta(p),d)
    print(t,'predicted vs observed effect, counts by signed half-units /2')
    print(np.bincount(((d*2+2)*5+u*2+2).astype(int),minlength=25).reshape(5,5))
    print('n predicted switch and observed',sel.sum(),(u!=0).sum())
    stat('exact signed support, per assignment', (p==y).mean(1))
    stat('marked exact signed support', (p[sel]==y[sel]).mean(1))
    stat('all four assignments correct',(p==y).all(1))
    stat('marked signs of effects correct', np.sign(d[sel])==np.sign(u[sel]))
    stat('signed magnitude observed / predicted',np.sign(d[sel])*u[sel],abs(d[sel]))
    stat('pooled magnitude bias all',d-u)
    stat('MSE', (u-d)**2)
    print('predicted and observed means, MAE, hit on observed effects',d.mean(),u.mean(),abs(u-d).mean(),
          (np.sign(u)==np.sign(d))[u!=0].mean())
    native = np.repeat(f['native'][:,-1:],4,axis=1)
    unshifted = np.repeat(supports(z['snaps'][:,np.flatnonzero(TIMES==t)[0],-1:]),4,axis=1)
    for name,guess in [('independent race',f['race']),('forecast ordinary',native),('actual ordinary',unshifted),
                       ('quarter horizon',f['grid'][:,4096//64-1]),
                       ('half horizon',f['grid'][:,8192//64-1]),
                       ('input signs at 2048',signed_inputs(f['pred'][:,list(EVAL).index(2048),:4]))]:
        print(name,'signed accuracy, marked signed accuracy, MSE',
              (guess==y).mean(),(guess[sel]==y[sel]).mean(),((delta(guess)-u)**2).mean())
        stat('MSE gain over '+name,(delta(guess)-u)**2-(d-u)**2)
    # Leave one out group expectations use actual outcomes of all other starts.
    for name,code in [('constant',np.zeros(len(d),int)),('input/contrast signs',
                     (sites(f['start'])>0)@np.array([1,2,4,8]))]:
        ref = np.zeros(len(u))
        for group in np.unique(code):
            m = code==group
            ref[m] = (u[m].sum()-u[m])/max(1,m.sum()-1)
        stat('MSE gain over LOO '+name, (ref-u)**2-(d-u)**2)
    stat('MSE gain vs zero on marked starts', (u[sel]**2-(d[sel]-u[sel])**2))
    # A pre-state policy picks a coupling for each start. A zero forecast mixes evenly.
    stat('policy gain vs always Same', .5*(np.sign(d)-1)*u)
    stat('policy gain vs always Cross', .5*(np.sign(d)+1)*u)


def dynamics(f,z):
    grid = z['grid']
    d = f['delta']
    print('time, mean predicted gap, actual, aligned/opp double-conflict gaps, exact signed agreement, '
          'opposite-readout-only accuracy, input-sign-only accuracy, same-input bilateral, opposite-input sole')
    for t in EVAL:
        ix = np.flatnonzero(TIMES==t)[0]
        y,pred = grid[:,t//64-1],f['grid'][:,t//64-1]
        actual = z['snaps'][:,ix,:4]
        np.testing.assert_array_equal(y,supports(actual))
        x = delta(y)
        a,b = f['aligned'],f['conflict']
        wi = signed_inputs(actual)
        rd = -np.sign(sites(actual)[...,2:]).mean(-1)
        print(t, *np.round([delta(pred).mean(),x.mean(),x[b&a].mean(),x[b&~a].mean(),
                            (pred==y).mean(),(rd==y).mean(),(wi==y).mean()],5),
              ((wi!=0)&(y==0)).sum(),((wi==0)&(y!=0)).sum())
    actual = onset(grid,d)
    pred = onset(f['grid'],d)
    sel = d!=0
    for j,title in enumerate(['first differing', 'sustained forecast direction']):
        u = actual[sel,j]
        p = pred[sel,j]
        print(title,'censored observed and predicted',sum(u>WARM),sum(p>WARM),'medians',np.median(u),np.median(p))
        stat('MAE '+title,abs(u-p))
        stat('MAE gain vs best fixed time',abs(u-np.median(u))-abs(u-p))
        stat('MAE gain vs cycled time',abs(u-np.roll(p,1))-abs(u-p))
        stat('within 128 '+title,abs(u-p)<=128)
    for name,cut,raw in [('early',4096,z['change']),('warm',WARM,z['total'])]:
        print(name,'first crossings by cell and repeated','a0,a1,d0,d1')
        print((raw[:,:4,2]>0).sum((0,1)),(raw[:,:4,2]>1).sum((0,1)))
        def when(a):
            return np.where((a>0)&(a<=cut),a,cut+1)
        true = when(raw[:,:4,0])
        pr = when(f['cross'][:,:4,0])
        err = abs(true-pr)
        for sl,tag in [(slice(2),'input'),(slice(2,4),'readout')]:
            y = err[:,:,sl]
            yes = true[:,:,sl]<=cut
            print(tag,'MAE on observed events and median',y[yes].mean(),np.median(y[yes]),
                  'missed, false alarms',(yes&(pr[:,:,sl]>cut)).sum(),(~yes&(pr[:,:,sl]<=cut)).sum())
            stat(tag+' censored MAE '+name,y.mean((1,2)))
            if cut==4096:
                race = abs(true[:,:,sl]-when(f['raceTime'][:,:,0,sl]))
                stat(tag+' MAE gain vs isolated race',(race-y).mean((1,2)))
