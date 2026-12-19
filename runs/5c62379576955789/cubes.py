"""Pair completion, gate routing and path interventions on independent replacement cubes."""
from itertools import combinations, product
import sys

import numpy as np

from scipy.special import ndtr

from az.field import unpack
from triples import COUNT, SAVE, POWER, TARGET, Results, answer, center, digest, hidden, stamp, weights

PAIRS = np.array(list(combinations(range(8),2)))
BITS = np.array(list(product((0,1),repeat=3)))
PARITY = np.prod(2*BITS-1, axis=1).astype(float)
HIST = np.r_[1.,-1.,-1.,1.]
SCALE = .125


def sample(seed,n):
    g = np.random.default_rng(seed)
    main = g.standard_normal((n,10))
    ij = PAIRS[g.integers(28,size=n)]
    alt = g.standard_normal((n,3))
    return main,ij,alt


def panel(x,ij,alt,t):
    """Corner 7 takes all main inputs. Other corners use one or more redraws."""
    y = np.broadcast_to(x,(8,len(x),10)).copy()
    rows = np.arange(len(x))
    for j,k in enumerate([ij[:,0],ij[:,1],t]):
        for i in np.nonzero(BITS[:,j]==0)[0]:
            y[i,rows,k]=alt[:,j]
    return y


def diff(a):
    return ((a[7]-a[6])-(a[5]-a[4]))-((a[3]-a[2])-(a[1]-a[0]))


def mixed(a):
    return (a[3]-a[2])-(a[1]-a[0])


def shape(w, x, ij, alt, t):
    """Compute only the four distinct pre-trigger states."""
    a,r,o = w
    grid = panel(x,ij,alt,t)
    d = hidden(w,grid[::2,:,:t].reshape(-1,t)).reshape(4,len(x),16) @ r.T
    before = d[:,None] + np.stack([alt[:,2],x[:,t]])[None,:,:,None]*a
    return before.reshape(8,len(x),16)


def route(w, x, ij, alt,t):
    a,r,o = w
    before = shape(w,x,ij,alt,t)
    h = np.maximum(before,0)
    if t==9:
        # Remove the mixed prefix drive ahead of the trigger.
        hp = mixed(before[::2])*.25
        simple = np.maximum(before-np.repeat(HIST,2)[:,None,None]*hp,0)
        return h,diff(h),diff(simple),np.zeros_like(h[0])
    h0 = h-PARITY[:,None,None]*diff(h)*SCALE
    def last(z):
        return np.maximum(z@r.T + x[:,None,9]*a,0)
    last0 = last(h0)
    out = last(h)
    return out,diff(out),diff(last0),.5*(diff(h)@r.T)


def hole(w, x, ij, alt, sites):
    """Restrict the held corner to selected receivers (hidden inputs at t<10 allowed)."""
    a,r,o = w
    old = panel(x,ij,alt,9)[:7]
    u = hidden(w,old.reshape(-1,10)).reshape(7,len(x),16)
    pred = -np.einsum('k,knd->nd',PARITY[:7],u)
    selected = np.array(sites)
    prefix = hidden(w,old[-1,:,:9])
    actual = np.maximum(prefix@r[selected].T+x[:,9,None]*a[selected],0)
    return pred@o.T, (actual-pred[:,selected])@o[:,selected].T


def signal(x,ij,alt,t):
    # In the alternating sum of the target, every pair term cancels.
    idx = np.column_stack([ij,np.full(len(x),t,dtype=int)])
    rows = np.arange(len(x))[:,None]
    p,q = ndtr(x[rows,idx]),ndtr(alt)
    def f(u):
        u = u[:,:,None]
        d = (p[:,None]>u).astype(float)-(q[:,None]>u)
        d[:,np.arange(3),np.arange(3)]=1
        u = u[:,:,0]
        return u**6*(7-9*u)*d.prod(2)
    v = f(p)-f(q)
    a = np.zeros_like(x)
    a[rows,idx] = v+v.sum(1,keepdims=True)/7
    return center(a)


def check():
    x,ij,b = sample(1937510,512)
    for t in (8,9):
        tr = signal(x,ij,b,t)
        rows=np.arange(len(x))
        xx = panel(x,ij,b,t)
        prob = np.empty_like(xx)
        for k,u in enumerate(ndtr(xx)):
            idx = np.column_stack((ij,np.full(len(x),t)))
            pos = np.take_along_axis(u,idx,axis=1).argsort(1)
            ranks = np.take_along_axis(idx,pos,axis=1)
            a,b0=ranks[:,2],ranks[:,1]
            top = 7*(1-u[rows,a])*u[rows,a]**6
            snd = u[rows,b0]**7
            prob[k] = ((1-top-snd)/7)[:,None]
            prob[k,rows,a]=top
            prob[k,rows,b0]=snd
            prob[k,rows,ranks[:,0]]=0
        print('cube T check',t,np.max(abs(diff(prob)-tr)))
        np.testing.assert_allclose(tr,diff(prob),atol=3e-14)



def choose(w,data,t):
    """Forecast triples carried by each receiver from a separate Gaussian design."""
    x,ij,alt = data
    _,delta,_,lin = route(w,x,ij,alt,t)
    a,r,o = w
    v = np.sum(center(o.T)**2,axis=1)
    scores = dict(exc=v*np.mean(delta**2,0),strength=v*a*a,
                  signal=np.mean((signal(x,ij,alt,t)@o)*(delta-lin),axis=0))
    return {k:np.argsort(-s)[:4] for k,s in scores.items()}


def ninth(w,x,ij,alt):
    """From only seven h9 and seven outputs, predict the eighth and its nonlinear contrast."""
    a,r,o = w
    old = panel(x,ij,alt,8)[:7]
    h = hidden(w,old[:,:,:9].reshape(-1,9)).reshape(7,len(x),16)
    guess = -np.einsum('k,knd->nd',PARITY[:7],h)
    previous = np.maximum(h@r.T+x[:,None,9]*a,0)
    b = -np.einsum('k,knd->nd',PARITY[:7],previous)
    held = np.maximum(guess@r.T+x[:,None,9]*a,0)
    return b@o.T,(held-b)@o.T,np.sum(guess<0)


def score_batch(w,x,ij,alt,t,sites,shams):
    # Primary predictions precede analysis of the held corner.
    if t==9:
        base,fore = hole(w,x,ij,alt,sites['exc'])
        nneg = 0
    else:
        base,fore,nneg = ninth(w,x,ij,alt)
    h,d,g,lin = route(w,x,ij,alt,t)
    a,r,o = w
    z = h[-1]@o.T
    y = z.argmax(1)
    task = answer(x)
    delta = d@o.T
    np.testing.assert_allclose(base,z-delta,atol=1e-10)
    def sparse(k):
        return d[:,k]@o[:,k].T
    if t==9:
        np.testing.assert_allclose(fore,sparse(sites['exc']),atol=1e-10)
    view = signal(x,ij,alt,t)
    f = view@o
    v = d-lin
    sz = np.sum(center(z)**2)
    vals = dict(n=len(x),wrong=np.sum(y!=task),negative=nneg,
                strict=np.sum(np.sort(z,1)[:,-2]<z.max(1)),
                energy=np.sum(center(delta)**2),scale=sz,
                signal=np.sum(f*d),new=np.sum(f*g),linear=np.sum(f*lin),
                target=np.sum(view**2),choice=np.sum(view*diff(TARGET[(h@o.T).argmax(-1)])),
                newPower=np.sum(center(g@o.T)**2),inner=np.sum(center(g@o.T)*center(delta)))
    def hits(winner):
        return np.array([np.sum(winner==y),np.sum((winner==y)&(y!=task)),
                         np.sum((winner!=task)&(y==task)),np.sum(winner!=task)])
    def predict(key,offset):
        v = hits((base+offset).argmax(1))
        for name,cnt in zip(('hit','recover','alarm','err'),v):
            vals[key+name]=cnt
    predict('pair',0.)
    predict('forecast',fore)
    predict('new',g@o.T)
    predict('carry',(d-g)@o.T)
    predict('sort',pin_offset(base,task))
    for key,k in sites.items():
        predict(key,sparse(k))
        vals[key+'Signal']=np.sum(f[:,k]*v[:,k])
    for name,cnt in zip(('hit','recover','alarm','err'),
                        np.mean([hits((base+sparse(k)).argmax(1)) for k in shams],0)):
        vals['sham'+name]=cnt
    # Only the terminal absolute-value contribution to the local Walsh coefficient changes.
    actual = (z-(v@o.T)*SCALE).argmax(1)
    same = (z+(v@o.T)*SCALE).argmax(1)
    changed = actual!=y
    vals.update(changed=changed.sum(),changedOnWrong=(changed&(y!=task)).sum(),
                fixed=np.sum(changed&(actual==task)),broken=np.sum(changed&(y==task)),
                opposite=np.sum(same!=y),negEdit=np.sum(h[-1]-v*SCALE<0))
    for key,change in (('pred',fore),('anti',-fore),('roll',np.roll(fore,1,axis=1)),
                       ('viaLinear',lin@o.T)):
        pred = (z-change*SCALE).argmax(1)
        hits0 = changed&(pred==actual)
        vals[key+'calls']=np.sum(pred!=y)
        vals[key+'hits']=hits0.sum()
        vals[key+'wrongHits']=np.sum(hits0&(y!=task))
    return vals


def pin_offset(z,task):
    p = -z.copy()
    p[np.arange(len(z)),task]+=1
    return p


def summarize(raw):
    n = raw['n']
    r = {k:raw[k]/n for k in ('changed','changedOnWrong','fixed','broken','opposite')}
    r['negGuess'] = raw['negative']/(16*n)
    r['negEdit'] = raw['negEdit']/(16*n)
    r['mixed'] = np.sqrt(raw['energy']/raw['scale'])
    r['newPower'] = raw['newPower']/raw['energy']
    r['newShare'] = raw['inner']/raw['energy']
    for key in ('pair','forecast','sham','exc','strength','signal','early','new','carry','sort'):
        r[key+'A'] = raw[key+'hit']/n
        r[key+'R'] = raw[key+'recover']/raw['wrong']
        r[key+'F'] = raw[key+'alarm']/n
    for key in ('pred','anti','roll','viaLinear'):
        r[key+'F1'] = 2*raw[key+'hits']/max(1,raw[key+'calls']+raw['changed'])
        r[key+'WrongRecall'] = raw[key+'wrongHits']/max(1,raw['changedOnWrong'])
    for key in ('signal','new','linear','choice','excSignal','strengthSignal','signalSignal','earlySignal'):
        r[key] = raw[key]/(n*8*float(POWER))
    return r


def summarize_all(rows,age,t):
    b = Results(len(rows))
    prefix = f'H3.{age}.{t+1}.'
    def values(key):
        return np.array([v[key] for v in rows])
    def report(name,v,cut=None):
        b.report(prefix+name,v,cut)
    main = age==4096 and t==9
    for k in rows[0]:
        report(k,values(k))
    for key in ('pair','sham','strength','new','carry'):
        for metric in ('A','R'):
            bounds = {'pairA':.005,'shamA':.002,'pairR':.003}
            cut = bounds.get(key+metric) if main else None
            report('forecast-'+key+metric,values('forecast'+metric)-values(key+metric),cut)
    for key in ('anti','roll','viaLinear'):
        report('pred-'+key,values('predF1')-values(key+'F1'))
    if age==4096:
        report('causalForecast',values('predF1'),.35)
        report('signedAdvantage',values('predF1')-values('antiF1'),.25)
        if t==8:
            report('ninth.agreement',values('forecastA')-values('pairA'),.008)
            report('ninth.errors',values('forecastR')-values('pairR'),.008)
            b.ratio(prefix+'newFraction',values('new'),values('signal'),.5)
            b.ratio(prefix+'earlyFraction',values('earlySignal'),
                    values('signal')-values('linear'),.3)


def run(dev=False):
    check()
    s = 1937530 if dev else 1925001
    eval_seed = 1937531 if dev else 1927000
    data = sample(s,8192)
    test = sample(eval_seed,32768)
    print('cube seeds',s,eval_seed,digest(*data),digest(*test))
    rng = np.random.default_rng(1937532 if dev else 1927001)
    tables = {(age,t):[] for age in (1024,4096) for t in (8,9)}
    def get(i,age):
        if dev:
            with np.load(SAVE/f'd{i}.npz') as src:
                return unpack(src[f'N{age}'][0],16,10)
        return weights(i,'N'+str(age))
    header=False
    for i in range(2 if dev else COUNT):
        for age,t in tables:
            w = get(i,age)
            sites = choose(w,data,t)
            other = get(i,2048 if age>1024 else age)
            sites['early'] = choose(other,data,t)['signal']
            shams = [rng.permutation(16)[:4] for _ in range(16)]
            print('sites',i,age,t+1,digest(*w),*(f'{k}={list(map(int,x))}' for k,x in sites.items()),
                  digest(*shams))
            counts={}
            for j in range(0,len(test[0]),2048):
                v = score_batch(w,*(a[j:j+2048] for a in test),t,sites,shams)
                for k,z in v.items():
                    counts[k] = counts.get(k,0)+z
            if not header:
                print('cubes columns',*counts)
                header=True
            stamp(f'cubes {i} {age} {t+1}',counts.values())
            tables[age,t].append(summarize(counts))
    for key,table in tables.items():
        summarize_all(table,*key)


if __name__=='__main__':
    run('dev' in sys.argv)
