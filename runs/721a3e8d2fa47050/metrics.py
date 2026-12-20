"""Curve summaries and paired whole-learner uncertainty."""
import numpy as np
from experiment import C, DOSES, BASE
from common import rng

def contrasts(z):
    return z[...,0,:] - z[...,1,:]

def curve(d, k):
    return contrasts(d['level'][:,DOSES])[...,k]

def sample(d, name, k=0):
    return contrasts(d['level'][:,list(d['names']).index(name)])[:,k]

def h(f):
    # Positive length of each linear piece, including exact zeros at one or both ends.
    a, b = f[...,:-1], f[...,1:]
    y, d = np.maximum(a,0)+np.maximum(b,0), abs(a)+abs(b)
    return np.divide(y,d,out=np.zeros_like(y,dtype=float),where=d>0).mean(-1)

def chord(f):
    return (1-C)*f[...,:1] + C*f[...,-1:]

def crossings(f):
    step = np.diff((f>0).astype(int), axis=-1)
    up, down = (step>0).sum(-1), (step<0).sum(-1)
    return ((f>0).all(-1), (f<=0).all(-1), (down==1)&(up==0),
            (up==1)&(down==0), up+down>1)

def mse(pred, truth):
    # Exact integral of the squared linear interpolant error on [0,1].
    z = pred-truth
    a,b = z[...,:-1], z[...,1:]
    return ((a*a + a*b + b*b)/3).mean(-1)

def emulators(p,k):
    v = curve(p,k)
    x = p['proj'][:,1,None]
    a = sample(p,'release',k)[:,None]
    cheap = np.c_[contrasts(p['level'][:,len(BASE):])[...,k], v[:,-1]]
    return {'forecast':v, 'chord':chord(v), 'K0':cheap,
            'rank1':a*(x*x+.9*C*(x-1)), 'symmetric':a*p['symmetric'],
            'projection':a*p['proj'][:,DOSES]}

def band(a):
    lo, hi = np.quantile(a[1:], [.025,.975])
    return f'{a[0]:+.7f} [{lo:+.7f},{hi:+.7f}]'

class Stats:
    def __init__(self,n,seed=5539000):
        base = np.full(n,1/n)
        self.B = np.vstack([base,rng(seed).multinomial(n,base,size=20000)/n])

    def mean(self,x):
        return band(self.B@x)

    def ratio(self,y,x):
        return band((self.B@y)/(self.B@x))

    def family(self,p,d):
        # Positive margin supports each registered statement.
        f,y = curve(p,0),curve(d,0)
        g = lambda name: sample(d,name)
        lift = y[:,0]-y[:,-1]
        rescue = lambda name: g(name)-y[:,-1]
        hp,hy = h(f),h(y)
        rival = emulators(p,0)['rank1']
        a = curve(d,1)
        ha,fa = h(a),h(curve(p,1))
        linear = {
            'P1 release G > .001':g('release')-.001,
            'P1 ordinary G < -.0004':-.0004-y[:,-1],
            'P1 c0 G > .0004':y[:,0]-.0004,
            'P1 c0 lift > .90 all m':lift-.90*rescue('all_m'),
            'P1 v lift < .00005':.00005-rescue('all_v'),
            'P1 v lift > -.00005':.00005+rescue('all_v'),
            'P1 direction lift > .70':rescue('direction')-.7*lift,
            'P1 length lift < .35':.35*lift-rescue('length'),
            'P1 shuffle lift < .35':.35*lift-rescue('shuffled'),
            'P1 ex-post K0 MAE < .00003':.00003-abs(y[:,0]-g('proxy')),
            'P2 c25 G > 0':y[:,1],
            'P2 c75 G < 0':-y[:,3],
            'P3 h MSE < .85 fixed':.85*(.52-hy)**2-(hp-hy)**2,
            'P3 G MSE < .75 rank1 (x1e6)':1.e6*(.75*mse(rival,y)-mse(f,y)),
            'P3 G signs > .70':(f*y>0).mean(1)-.70,
            'P3 h MSE < .95 chord':.95*(h(chord(f))-hy)**2-(hp-hy)**2,
            'P4 A lift < .0015':.0015-(a[:,0]-a[:,-1]),
            'P4 A lift > -.0015':.0015+(a[:,0]-a[:,-1]),
            'P4 h_A MSE < fixed':(.5-ha)**2-(fa-ha)**2,
            'P5 +8 < .35 of +2':.35*lift-(g('8_both')-g('8_ordinary')),
            'P5 +32 < .35 of +2':.35*lift-(g('32_both')-g('32_ordinary')),
            'P5 +3 direct < both':g('3_both')-g('3_weights')
        }
        e = h(self.B@f)-h(self.B@y)
        names = list(linear)+['P2 pooled h error < .15','P2 pooled h error > -.15']
        b = np.c_[self.B@np.stack(list(linear.values()),axis=1), .15-e,.15+e]
        mu,se = b[0],np.std(b[1:],axis=0,ddof=1)
        assert min(se)>0
        q = np.quantile(np.max(abs(b[1:]-mu)/se,axis=1),.95)
        print('Primary margins. Positive supports. Paired percentile and simultaneous 95% bands.')
        print('critical %.6f; supported %d opposite %d unresolved %d of %d' %
              (q,sum(mu-q*se>0),sum(mu+q*se<0),sum(abs(mu)<=q*se),len(names)))
        for j,name in enumerate(names):
            lo,hi = mu[j]-q*se[j],mu[j]+q*se[j]
            print(f'{name:34} {band(b[:,j])} [{lo:+.7f},{hi:+.7f}]',
                  'support' if lo>0 else 'opposite' if hi<0 else 'open')
