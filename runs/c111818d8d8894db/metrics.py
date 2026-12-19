"""Per-start outcomes. All outer inference treats the start as the sampling unit."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp

from az import field, response
from design import WAVE_TESTS, contrasts, make
from pulse import B,D,N,REC,T,WIDTH,read,seed
from trials import delta

PRIMARY = ('FP','FQ','FX','FY','HP','HQ','HX','HY')
METHODS = ('H','K','diag','none','common','top')
ACTIVE = ('FP','FQ','FA','FN','Fcut','Fsham')
PASSAGE = (2,8,32,64)
JUDGED = ('FP','FQ','FX','FL','FR','Fsmall','Fbig','Ftune','Fzero','Ffixed','Ffixed0','Fgain','Fgain0',
          'FA','FN','FB','FI','FW','FC','FK','FM','Fcut','Fsham','HA','HW','HN','HP','HX','HQ')
REPEAT = ('FP','FQ','FA','FN','FB','FW','Fcut','Fsham','HA','HW','HN')


def square(x):
    return (x*x).sum()


def sign(x,y):
    return .5+.5*(np.sign(x)*np.sign(y)).mean()


def trajectory_stats(b,p,r,age,repeat=False):
    V, s, lam = b['V'],b['s'],b['val']
    q = V[:,0]
    G = b['G2' if repeat else 'G']
    row = {}
    for rate in ('F','H'):
        h = p[rate+'h']
        row[rate+'E'] = p[rate+'E']
        row[rate+'Fisher'] = p[rate+'Fisher']
        row[rate+'var'] = .5*b['C']*square(h[::2]-h[1::2])
        row[rate+'Fvar'] = .5*lam[0]/B*square(h[::2]-h[1::2])
    row['mean_batch_C'] = 2*((contrasts(G)@q)**2).mean()
    for name in make(b,age,repeat):
        z = delta(r[name],s)[:T]
        y = z@q
        yh = p[name+'y']
        row[name+'.y'] = y[-1]
        row[name+'.p'] = yh[-1]
        row[name+'.y2'] = square(y)
        row[name+'.err'] = square(y-yh)
        if name[1] in ('p','q'):
            continue
        row[name+'.z2'] = square(z[-1])
        row[name+'.movement'] = square(np.diff(r[name][:,:T],axis=1,prepend=np.broadcast_to(b['root'][0],(2,1,WIDTH))))/2
        row[name+'.oddstep'] = square(np.diff(z,axis=0,prepend=np.zeros((1,WIDTH)))*s)
        row[name+'.w2'] = square(z[-1]*s)
        row[name+'.H2'] = lam@((z[-1]@V)**2)
        row[name+'.end_vratio'] = ((response.scale(r[name+'mv'][:,1],age+T)/s)**2@(q*q)).mean()
        if name+'_H' in p:
            for method in METHODS:
                f = p[name+'_'+method]
                pre = name+'.'+method
                row[pre+'.end'] = f[-1]@q
                row[pre+'.err'] = square(y-f@q)
                row[pre+'.R'] = sign(z[:,REC],f[:,REC])
                row[pre+'.R32'] = sign(z[-1,REC],f[-1,REC])
                row[pre+'.errW'] = square((f[-1]-z[-1])*s)
        if name in ACTIVE and not repeat:
            for j,delay in enumerate(PASSAGE):
                late = delta(r[name][:,T+j],s)
                row[f'{name}+{delay}.y'] = late@q
                row[f'{name}+{delay}.z2'] = square(late)
    return row


def dynamics(b,p,r,a,age):
    q,s = b['V'][:,0],b['s']
    axis = a['axis']
    row = dict(kF=p['Fk'], kH=p['Hk'], a=b['val'][0]*response.rates(D,age,1)[0],
               lam=b['val'][0],C=b['C'], normB=np.linalg.norm(b['even'][1:]), cubic=b['cubic'],
               radius=b['radius'],qShamDot=b['sham']@q,bShamDot=a['sham']@axis,
               bShamQ=a['sham']@q, aK=b['kval'][0]*response.rates(D,age,1)[0],
               qK=abs(b['U'][:,0]@q))
    if age==4096:
        f = np.array([[delta(r[f'F{phase}{k}'][:,T-1],s)@q for phase in 'pq'] for k in range(1,T//2)])
        k = np.argmax((f**2).sum(1))+1
        row['sweep.k'] = k
        row['sweep.ratio'] = np.linalg.norm(f[int(p['Fk'])-1])/np.linalg.norm(f[k-1])
    for j,name in enumerate(WAVE_TESTS):
        z = delta(r[name],s)[:T]
        center = (r[name][:,:T].mean(0)-a['native'])/s
        y = z@q
        y0 = p[name+'y']
        mid = center@axis
        row[name+'.mid'] = mid[-1]
        row[name+'.pmid'] = p['mid'][-1,j]
        row[name+'.m2'] = square(mid)
        row[name+'.em2'] = square(mid-p['mid'][:,j])
        row[name+'.dotmid'] = mid@p['mid'][:,j]
        row[name+'.pm2'] = square(p['mid'][:,j])
        row[name+'.off2'] = square(center[-1])
        row[name+'.offerr'] = square(center[-1]-p['ortho'][j])
        row[name+'.outside'] = (abs(y)>b['radius']).mean()
        row[name+'.poutside'] = (abs(p['joint'][:,j])>b['radius']).mean()
        for key in ('joint','scalar','vonly','nox','nov','nocubic','neither'):
            f = p[key][:,j]
            row[name+'.'+key+'.err'] = square(y-f)
            row[name+'.'+key+'.end'] = f[-1]
        if name not in ('FP','FQ'):
            continue
        row[name+'.base'] = square(y0)
        for code in ('C','S','V','VC','VS'):
            w = a[name+code]
            yy = delta(w,s)@q
            row[name+'.'+code+'.err'] = square(yy-y0)
            row[name+'.'+code+'.y'] = yy[-1]
            row[name+'.'+code+'.maxmid'] = abs(((w.mean(0)-a['native'])/s)@axis).max()
        for vkey in ('','V'):
            row[name+'.'+vkey+'dose'] = square(a[name+vkey+'D'])
    return row


class Eval(NamedTuple):
    pred: np.ndarray
    acc: float
    ce: float
    margin: np.ndarray


@lru_cache(maxsize=4)
def panel(dev=False,extra=False):
    seeds = ([1918920] if extra else [1918900,1918901]) if dev else ([1906102] if extra else [1906100,1906101])
    x = np.vstack([np.random.default_rng(j).normal(size=(4096,N)) for j in seeds])
    return x, x.argsort(1)[:,-2]


def evaluate(w,x,y):
    a,r,o = field.unpack(w,D,N)
    h = np.zeros((len(x),D))
    for v in x.T:
        z = h@r.T
        z += v[:,None]*a
        np.maximum(z,0.,out=h)
    z = h@o.T
    pred = z.argmax(1)
    true = z[np.arange(len(x)),y]
    # True-class vs all-class log score and margin against the strongest wrong answer.
    ce = (logsumexp(z,axis=1)-true).mean()
    z[np.arange(len(x)),y] = -np.inf
    return Eval(pred,(pred==y).mean(),ce,true-z.max(1))


def answers(b,p,r,a,age,i,repeat=False):
    x,y = panel(i<0)
    q,s = b['V'][:,0],b['s']

    row = {}
    def ev(w):
        return evaluate(w,x,y)
    def changes(label,plus,minus):
        chg = plus.pred!=minus.pred
        row[label+'.chg'] = chg.mean()
        row[label+'.fix'] = (chg&(plus.pred==y)).mean()
        row[label+'.break'] = (chg&(minus.pred==y)).mean()
        row[label+'.wrong'] = (chg&(minus.pred!=y)&(plus.pred!=y)).mean()
    def forecast(label,plus,minus,pplus,pminus):
        row[label+'.ask'] = (pplus.pred!=pminus.pred).mean()
        row[label+'.hit'] = ((pplus.pred==plus.pred)&(pminus.pred==minus.pred)&(plus.pred!=minus.pred)).mean()
        dy = plus.margin-minus.margin
        dh = pplus.margin-pminus.margin
        row[label+'.margin_sign'] = sign(dh,dy)
        row[label+'.margin_sse'] = square(dh-dy)/len(x)
        row[label+'.acc'] = pplus.acc-pminus.acc
        row[label+'.ce'] = pplus.ce-pminus.ce
    states = {key:tuple(ev(w) for w in wpair[:,T-1]) for key,wpair in r.items()
              if key in (REPEAT if repeat else JUDGED)}
    for name,(plus,minus) in states.items():
        native = states[name[0]+'N'][0]
        changes(name,plus,minus)
        row[name+'.acc'] = .5*(plus.acc+minus.acc)
        row[name+'.ce'] = .5*(plus.ce+minus.ce)
        row[name+'.net'] = row[name+'.acc']-native.acc
        row[name+'.excess'] = row[name+'.ce']-native.ce
        row[name+'.pmacc'] = plus.acc-minus.acc
        row[name+'.pmce'] = plus.ce-minus.ce
        row[name+'.margin2'] = square(plus.margin-minus.margin)/len(x)
        if name in ('FN','HN'):
            row[name+'.untouched'] = plus.acc
            row[name+'.untouched_ce'] = plus.ce
        if name in ('FP','FA','Ftune','FQ','Fzero','FB'):
            changes(name+'.vsN+',plus,native)
            changes(name+'.vsN-',minus,native)
        if repeat or name not in ('FP','FA','Ftune','FQ'):
            continue
        w0 = r[name][1,T-1]
        z = delta(r[name][:,T-1],s)
        oracle = (z@q)
        options = {'measQ': q*oracle, 'measSham': b['sham']*oracle}
        if name+'_H' in p:
            options.update({m:p[name+'_'+m][-1] for m in METHODS})
        if name in WAVE_TESTS:
            j = WAVE_TESTS.index(name)
            options['joint'] = q*p['joint'][-1,j]
            # Forecast both signs from the actual common ordinary endpoint.
            center = r['FN'][0,T-1]+s*p['ortho'][j]
            d = options['joint']*s
            forecast(name+'.jointN',plus,minus,ev(center+d),ev(center-d))
        for label,d in options.items():
            forecast(name+'.'+label,plus,minus,ev(w0+2*s*d),minus)
        if name in ('FP','FA'):
            mid = p['Fcenter' if name=='FP' else 'Famid']
            for label,base in (('batch',mid),('cut',b['root'][0])):
                d = s*options['H']
                forecast(name+'.'+label,plus,minus,ev(base+d),ev(base-d))
    if not repeat:
        for name in ACTIVE:
            for j,delay in enumerate(PASSAGE):
                plus,minus = (ev(w) for w in r[name][:,T+j])
                label = f'{name}+{delay}'
                changes(label,plus,minus)
                row[label+'.acc'] = .5*(plus.acc+minus.acc)
                row[label+'.ce'] = .5*(plus.ce+minus.ce)
        for name in ('FP','FQ'):
            for code in ('C','S','V','VC','VS'):
                changes(name+'.'+code,*(ev(w) for w in a[name+code][:,-1]))
    return row


def metrics(i,age):
    b,p,r,a = (read(key,i,age) for key in ('bank','pred','trial','clamp'))
    row = dict(seed=seed(i,0),age=age)
    row.update(trajectory_stats(b,p,r,age))
    row.update(dynamics(b,p,r,a,age))
    row.update(answers(b,p,r,a,age,i))
    p2,r2 = (read(key,i,age) for key in ('pred2','trial2'))
    other = trajectory_stats(b,p2,r2,age,True)
    other.update(answers(b,p2,r2,a,age,i,True))
    row.update({'rep.'+key:v for key,v in other.items()})
    assert np.isfinite(list(row.values())).all()
    return row
