"""Exploratory transfer of checkpoint-level forecasts. Use independent test panels for MSE."""
import sys
import numpy as np
from forecast import SCALES
from grids import tables
from intervene import choices
from model import CACHE, END, NAMES, STOPS, forward, lookup, weights


def energy(col=9):
    # Read the saved direct estimates. Condition on their finite-sample error.
    lines = (CACHE/'08-energy.txt').read_text().splitlines()
    rows = [s.split() for s in lines if s.startswith('direct 10 ')]
    e = {(int(s[3]),s[2]):float(s[col].split('(')[0]) for s in rows}
    assert len(e)==61
    return e


def outcomes(x,name,t):
    tab = tables(10,name,t)['G']
    f = forward(weights(name,t),x)
    rank = (-x).argsort(1)
    values = []
    for c in SCALES:
        g = lookup(tab,c*x)[1]
        z = choices(c*f,g,rank,False)
        values.append([z['f'].astype(float)-z['g'],z['rot']-z['g']])
    return np.array(values)


def predict(e,obs,test,i):
    # obs axes are time, model, scale, metric. Separate fits for each scale and metric.
    def slope(u,y):
        return np.einsum('tn,tnsm->sm',u,y)/(u*u).sum()
    step = obs.mean(1)
    mu = e.mean(1)
    b = slope(e-mu[:,None],obs-step[:,None])
    delta = (test-mu[i])[:,None,None]
    out = {'step':step[i], 'prop':test[:,None,None]*slope(e,obs),
           'linear':obs.mean((0,1))+(test-e.mean())[:,None,None]*slope(e-e.mean(),obs),
           'step+energy':step[i]+delta*b,
           'step+clipped':step[i]+(np.clip(test,e.min(),e.max())-mu[i])[:,None,None]*b}
    clipped = np.clip(test,e.min(),e.max())[:,None,None]
    out['prop-clipped'] = clipped*slope(e,obs)
    out['linear-clipped'] = obs.mean((0,1))+(clipped-e.mean())*slope(e-e.mean(),obs)
    return out,b


def cross_mse(a,b):
    # Two independent panels share inputs within each panel. Cross-product removes test noise.
    ma,mb = a.mean(-1),b.mean(-1)
    estimate = (ma*mb).mean()
    x,y = ((a*mb[...,None]).mean(0),(b*ma[...,None]).mean(0))
    return estimate,x,y


def format_mse(r,ref=None):
    m,x,y = r
    if ref is not None:
        m,x,y = (u-v for u,v in zip(r,ref))
    se = np.sqrt((np.var(x,ddof=1)+np.var(y,ddof=1))/len(x))
    return f'{m:.8f}({se:.8f})'


def run(count,short=False):
    state = energy()
    times = (0,END) if short else STOPS
    dev = np.random.default_rng(967260).normal(size=(count,10))
    e = np.array([[state[t,m] for m in NAMES[:2]] for t in times])
    obs = np.array([[outcomes(dev,m,t).mean(-1) for m in NAMES[:2]] for t in times])
    keys = [(t,m) for t in times for m in NAMES[2:5]] + [(END,'example')]
    i = np.array([times.index(t) for t,m in keys])
    test = np.array([state[key] for key in keys])
    pred,b = predict(e,obs,test,i)
    print('PCG64 967260 dev s0 s1, 967261/2 transfer, rows/panel',count,
          'scales',SCALES,'metrics F-G rot-G')
    print('Energy dev range',e.min(),e.max(),'extrapolation count excl example',
          ((test[:-1]<e.min())|(test[:-1]>e.max())).sum(),'of',len(test)-1,
          'slopes within-step by scale and metric',b.tolist(),flush=True)
    assert all(v.shape==(len(keys),len(SCALES),2) for v in pred.values())
    x = np.vstack([np.random.default_rng(s).normal(size=(count,10)) for s in (967261,967262)])
    panel = np.array([outcomes(x,m,t) for t,m in keys])
    for k,c in enumerate(SCALES):
        for j,metric in enumerate(('F-G','rot-G')):
            data = panel[:,k,j]
            print('test',c,metric,f'cross-panel MSE s2/3/4 {len(times)} stops, difference to time, example final observed',
                  round(data[-1].mean(),6),'and predicted')
            for key,p in pred.items():
                a,d = np.split(data[:-1]-p[:-1,k,j,None],2,axis=1)
                row = cross_mse(a,d)
                if key=='step':
                    ref = row
                print(' ',key,format_mse(row),format_mse(row,ref),round(p[-1,k,j],6))
                if key in ('step','step+energy','step+clipped'):
                    print('    MSE s2 s3 s4',*(format_mse(cross_mse(a[l::3],d[l::3])) for l in range(3)))
    for col in (-2,-1):
        half = energy(col)
        dev_e = np.array([[half[t,m] for m in NAMES[:2]] for t in times])
        estimates,_ = predict(dev_e,obs,np.array([half[key] for key in keys]),i)
        for key in ('step+energy','step+clipped'):
            a,d = np.split(panel[:-1]-estimates[key][:-1,...,None],2,axis=-1)
            print('anchor split',col+3,key,'cross-panel MSE by scale and metric',
                  (a.mean(-1)*d.mean(-1)).mean(0).tolist())
    if short:
        np.testing.assert_allclose(outcomes(x[:count],'s2',END),panel[3,:,:,:count])


if __name__=='__main__':
    run(int(sys.argv[1]),len(sys.argv)>2)
