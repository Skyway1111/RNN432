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


def exposure(z):
    origin = z['cut'][:,-1]
    g = origin[:,1]/.1
    energy = np.sum(g*g,axis=1)
    print('native first gradient norm and ratio pulse/native, quantiles 0,.1,.5,.9,1')
    print(np.quantile(np.sqrt(energy),[0,.1,.5,.9,1]),np.quantile(SIZE*np.sqrt(2/energy),[0,.1,.5,.9,1]))
    before = z['cut'][:,:4]
    excess = before[:,:,2]-origin[:,None,2]
    idx = np.arange(4)
    print('direct v contribution fraction .05, median, .95 on marked sites, all assignments')
    for t,state in zip((512,2048),z['saved'].swapaxes(0,1)):
        for sites0 in (idx//2,8+idx%2):
            fraction = .999**(t-1)*excess[:,idx,sites0]/state[:,idx,2,sites0]
            print(t,sites0,np.quantile(fraction,[.05,.5,.95]))
    # Absolute upper bound on cumulative contribution of first-step m through fixed denominators.
    t = np.arange(1,WARM)
    terms = rates(t)*.1*.9**t*np.sqrt((1-.999**(1+t))/(.001*.999**t))/(1-.9**(1+t))
    for ix,size in [(idx//2,SIZE),(8+idx%2,SIZE/np.sqrt(2))]:
        u = size/np.sqrt(before[:,idx,2,ix]/.001)
        print('pathwise direct m displacement bound',ix,terms.sum(),np.max(u)*terms.sum())


def controls(f,core,z,moves):
    print('controls and moved forecasts',digest(z),digest(moves))
    where = np.searchsorted(f['seed'],z['seed'])
    np.testing.assert_array_equal(f['seed'][where],z['seed'])
    np.testing.assert_array_equal(z['seed'],moves['seed'])
    np.testing.assert_array_equal(z['snaps'][:,:,:4],core['snaps'][where,:,:4])
    np.testing.assert_array_equal(z['snaps'][:,:,-1],core['snaps'][where,:,-1])
    print('matched distances max absolute discrepancy',z['norm_error'].max())
    cut = z['cut'][:,:-1].reshape(len(where),len(MODES),4,3,10)
    base = z['cut'][:,-1:]
    for h in (MODES.index('v'),MODES.index('square')):
        np.testing.assert_array_equal(cut[:,h,:,:2], np.broadcast_to(base[:,:,:2],cut[:,h,:,:2].shape))
    np.testing.assert_array_equal(cut[:,0,:,2],cut[:,MODES.index('v'),:,2])
    v = cut[:,MODES.index('square'),:,2]-base[:,:,2]
    for sl in [slice(0,2),slice(6,10)]:
        np.testing.assert_allclose(v[:,:,sl].sum(2),.001*SIZE**2,atol=1e-14,rtol=0)
    x = (v[:,:,:2]-v[:,:,:2].mean(1,keepdims=True))
    o = (v[:,:,6:]-v[:,:,6:].mean(1,keepdims=True))
    gram = np.einsum('nki,nkj,k->nij',x,o,CONTRAST)
    theory = (.001**2*SIZE**4/4)*np.array([[1,-1,1,-1],[-1,1,-1,1]])
    print('square-only v covariance contrast maximum error, versus entry magnitude',abs(gram-theory).max(),
          abs(theory).max())
    assert abs(gram-theory).max()<1.e-12
    target = f['delta'][where]
    sel = target!=0
    print('target values',np.unique(target,return_counts=True))
    w = z['snaps'][:,-1,:-1].reshape(len(where),-1,4,10)
    y = supports(w)
    ordinary = supports(z['snaps'][:,-1,-1])
    obs = delta(y)
    s = np.sign(target[sel])
    signed = s[:,None]*obs[sel]
    for h,(mode,scale) in enumerate(zip(MODES,SCALES)):
        tag = f'{mode} s={scale}'
        stat('signed '+tag,signed[:,h])
        print('  support agreement with full, native, absolute Delta, raw Delta for forecast zeros',
              (y[sel,h]==y[sel,0]).mean(),(y[sel,h]==ordinary[sel,None]).mean(),
              abs(obs[sel,h]).mean(),obs[~sel,h].mean() if (~sel).any() else 'n/a')
        if h:
            stat('full minus '+tag,signed[:,0]-signed[:,h])
        if mode in ('m','v','square','common'):
            stat('fraction of full '+tag,signed[:,h],signed[:,0])
    field = supports(moves['move'])
    ids = [MODES.index('move'+str(at)) for at in SHIFT]
    truth = y[:,ids]
    d = delta(field)
    u = delta(truth)
    print('history update time by marked prediction, truth, count exact')
    for k,at in enumerate(SHIFT):
        pos = np.flatnonzero(TIMES==at)[0]
        offset = ids[k]*4
        np.testing.assert_array_equal(z['snaps'][:,:pos+1,offset:offset+4],z['snaps'][:,:pos+1,:4])
        print(at,(d[sel,k]*s).mean(),(u[sel,k]*s).mean(),(field[sel,k]==truth[sel,k]).mean())
    stat('move 8192 minus 512, marked',s*(u[sel,2]-u[sel,0]))
    stat('moved forecast all assignments', (field[sel]==truth[sel]).mean((1,2)))
    error = np.mean((u[sel]-d[sel])**2,axis=1)
    stat('moved forecast MSE',error)
    for name,rival in [('initial',target[:,None]),('replacement',-target[:,None]),
                       ('residual mix',target[:,None]*(1-2*.999**(np.array(SHIFT)-1))),
                       ('zero',np.zeros((len(target),1)))]:
        stat('MSE gain vs '+name,((u[sel]-rival[sel])**2).mean(1)-error)
    for t in [32,64,512,2048,WARM]:
        q = z['snaps'][:,np.flatnonzero(TIMES==t)[0],:-1].reshape(len(where),-1,4,10)
        print('Linf W gap full vs v, m, square at',t,'median and max',
              np.quantile(abs(q[:,1:4]-q[:,:1]).max((2,3)),[.5,1],axis=0))


def review():
    f,z = load('forecast'),load('pulse')
    np.testing.assert_array_equal(z['seed'],f['seed'])
    print('P2 ordinary held starts n, endpoints',len(z['seed']),z['seed'][[0,-1]],digest(f),digest(z))
    print('contrast signed Same−Cross. Arms',ORDER,'input i, output j')
    exposure(z)
    import blind
    blind.report(f,z,load('blind'))
    dynamics(f,z)
    forecast(f,z,WARM)
    warm = endpoints(f,z,WARM)
    controls(f,z,load('controls'),load('move'))
    alt = load('alternate')
    print('P2 independent future same pulse signs and assignments',len(alt['seed']),digest(alt))
    p = take(f,slice(len(alt['seed'])))
    np.testing.assert_array_equal(p['seed'],alt['seed'])
    y = endpoints(p,alt,WARM,False)
    q = endpoints(p,alt,END)
    print('same support across independent futures',(y==warm[:len(y)]).mean(),
          '32768 lost/gained',((y==0)&(q!=0)).sum(),((y!=0)&(q==0)).sum())


if __name__=='__main__':
    review()
