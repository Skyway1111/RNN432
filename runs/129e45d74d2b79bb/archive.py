"""Bridge to the earlier 64 runs. Existing evidence, excluded from all fresh-start tests."""
from hashlib import sha256
from io import BytesIO
from subprocess import check_output
import sys

import numpy as np

from forecast import fields,design
from pack import load
from report import Results,rho
from score import QFIELDS,panel,quartets,receiver,unpack
from spec import BASE,HERE,SHORT,TEST

ROOT = '6b57daa:runs/d4079411d246c87c/'
PRIOR = dict(weights='1bbd99bd38a4f52b49f9b2931acb7f65ab57329ba7e01f232e32f1a331d37510',
             scores='3c2585b18036cf0f14bfd0402a09cb921dbe401e69540a1f971d5c2f880ac9e9')
CELLS = [('T',0),('N',0),('AC',SHORT),('NC',SHORT),('KC',SHORT),('AC',BASE),('NC',BASE)]


def read(key):
    raw = check_output(['git','show',ROOT+key+'.npz'])
    assert sha256(raw).hexdigest()==PRIOR[key]
    with np.load(BytesIO(raw)) as z:
        return dict(z)


def prep(n):
    z = read('weights')
    old = read('scores')
    original = panel(813100,16384,1024)[0]
    new = [panel(TEST+j,8192,1024)[0] for j in range(2)]
    force = design(TEST+10,16384)
    x = np.random.default_rng(TEST+11).normal(size=(65536,10))
    series,forecasts = [],[]
    delta = []
    cols = 'R10 pair H L old2H oldML lastH lastL positiveI I G Ii R9'.split()
    for i in range(n):
        pre,post = z['pre'][i],z['post'][i]
        states = [pre[1,-1],pre[0,-1],post[1,1],post[0,1],post[3,1],post[1,-1],post[0,-1]]
        fixed = receiver(unpack(states[0]))
        ds,g,q = fields(states[0].astype(float),force,x)
        forecasts.append([ds@(-g/(np.sqrt(q)+1e-8)),ds@(-g),ds@ds])
        scores = []
        for j,(a,t) in enumerate(CELLS):
            w = unpack(states[j])
            if t:
                obs = quartets(w,original,fixed)
                arm = {'AC':1,'NC':0,'KC':3}[a]
                idx = np.searchsorted(old['times'],BASE+t)
                values = old['scores'][0,i,arm,idx]
                gap = [abs(obs[QFIELDS.index(k)]-values[list(old['fields']).index(k)]) for k in cols]
                assert max(gap)<1e-10
                delta.extend(gap)
            scores.append(np.mean([quartets(w,ps,fixed) for ps in new],0))
        series.append(np.stack(scores))
        if i%16==15:
            print('Previous archive recalculated',i+1)
    print('Archived original panel values checked',len(delta),'max absolute error',max(delta))
    if n==64:
        np.savez_compressed(HERE/'previous.npz',scores=np.stack(series),forecasts=np.array(forecasts),
                            cells=CELLS,fields=QFIELDS)


def report(data):
    r = Results(data)
    with np.load(HERE/'previous.npz') as old:
        np.testing.assert_array_equal(old['cells'],np.array(CELLS))
        np.testing.assert_array_equal(old['fields'],QFIELDS)
        scores = old['scores']
        forecasts = old['forecasts']
    print('Archive 6b57daa, 813000..63. Descriptive new minus previous at identical evaluation inputs.')
    print('Previous data RNG keyed to training seed, new independent prefix/suffix keys. No shared training starts.')
    draw = np.random.default_rng(TEST+30).integers(64,size=(20000,64))
    for field in ('R10','H','L','G','Dloss','R9'):
        prior = scores[:,:,QFIELDS.index(field)]
        new = np.stack([r.value(a,t,field) for a,t in CELLS],1)
        for i,j in [(1,0),(2,4),(2,3),(5,6)]:
            x,y = prior[:,i]-prior[:,j],new[:,i]-new[:,j]
            name = f'{field} {CELLS[i]}-{CELLS[j]}'
            r.emit(name,y.mean()-x.mean(),r.counts@y-x[draw].mean(1),suffix=f' prior={x.mean():.7g} new={y.mean():.7g}')
    early = scores[:,2,QFIELDS.index('R10')]
    late = scores[:,5,QFIELDS.index('R10')]
    for name,u in list(zip(('hard diagonal','gradient','d squared'),forecasts.T))+[
            (k,scores[:,0,QFIELDS.index(k)]) for k in ('R10','H','L','G','Dloss')]:
        print('previous T rho, AC 4096 / AC 65536',name,f'{rho(u,early):.7f}',f'{rho(u,late):.7f}')


if __name__=='__main__':
    if sys.argv[1]=='report':
        report(load())
    else:
        prep(int(sys.argv[1]))
