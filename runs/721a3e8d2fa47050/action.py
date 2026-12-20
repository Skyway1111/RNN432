"""Forward test at frozen forecasts, including doses strictly between grid points."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import process_time
import numpy as np

import experiment as job
from common import HOME, R, load, store, stream
from metrics import chord, contrasts, crossings, curve, h
from hardscore import scores

METHODS = ('individual', 'chord', 'pooled', 'fixed')
OFFSETS = np.array([-.20,0,.20])
CONTROL = ('ordinary','c0','along_release','shuffled')
ROWS = 8192

def targets(p):
    z = curve(p,0)
    return np.stack((h(z),h(chord(z)),np.full(len(z),h(z.mean(0))),np.full(len(z),.52)),axis=1)

def action(i, pred, w, first, end):
    c = (pred[:,None]+OFFSETS).clip(0,1)
    doses = np.r_[c.ravel(), (pred[2]+np.array([-.1,.1])).clip(0,1)]
    lo, hi = end
    test = lo + doses[:,None,None]*(hi-lo)
    # Nearest direction to initial branch difference at the c0 step's angle and length.
    ordinary = hi[:,R]-first[:,R]
    corrected = lo[:,R]-first[:,R]
    e = ordinary / job.norm(ordinary)
    fixed = (corrected*e).sum(1,keepdims=True)*e
    ref = hi.copy()
    raw = w[:,R]-w[:,R].mean(0)
    def control(axis):
        v = axis-(axis*e).sum(1,keepdims=True)*e
        out = ref.copy()
        out[:,R] = first[:,R]+fixed+v*job.norm(corrected-fixed)/job.norm(v)
        return out
    along = control(raw)
    sham = control((corrected-ordinary)[:,stream(i,32768,8).permutation(256)])
    same = np.stack([along,sham])
    err = max(abs(job.norm(same-first)-job.norm(lo-first)).max(),
              abs(job.norm(same-hi)-job.norm(lo-hi)).max())
    assert err < 1.e-11,err
    weights = np.concatenate([test,np.stack([hi,lo,along,sham])])
    x = stream(i,32768,20).standard_normal((ROWS,9))
    out = scores(weights.reshape(-1,432),x)[0][:,:2].reshape(-1,2,2)
    return dict(dose=c, level=out[:c.size].reshape(*c.shape,2,2), narrow=out[-6:-4], ctrl=out[-4:], err=err)

def run(count):
    p,d = [load(HOME/f'{stage}_main.npz') for stage in ('prior','live')]
    np.testing.assert_array_equal(p['ids'],d['ids'])
    c = targets(p)
    def one(i):
        return action(i,c[i],p['w'][i],d['first'][i],d['endpoints'][i])
    tic = process_time()
    rows = []
    with ThreadPoolExecutor(2) as pool:
        for i,v in enumerate(pool.map(one,range(count)),1):
            rows.append(v)
            if i==1 or i%32==0:
                print('action',i,'CPU',round(process_time()-tic,2))
    out = {k:np.stack([v[k] for v in rows]) for k in rows[0]}
    path = HOME/'action.npz'
    if count == len(d['ids']):
        store(path,ids=d['ids'],methods=METHODS,controls=CONTROL,**out)
    elif path.exists():
        z=load(path)
        for k,v in out.items():
            np.testing.assert_array_equal(v,z[k][:count])
        print('exact action subset',count)

def report(p,s):
    z = load(HOME/'action.npz')
    np.testing.assert_array_equal(z['ids'],p['ids'])
    np.testing.assert_array_equal(z['dose'][:,:,1],targets(p))
    pred = crossings(curve(p,0))[2]
    v = contrasts(z['level'])
    bracket = (v[:,:,0,0]>0)&(v[:,:,2,0]<0)
    print('\nForward action test at forecasts on independent j20. G[lo center hi], A[lo center hi], MAE to zero G, bracket, bracket on forecast-down subset',sum(pred))
    for j,label in enumerate(METHODS):
        print('  ',label,*np.round(v[:,j].mean(0).T,8),s.mean(abs(v[:,j,1,0])),
              s.mean(bracket[:,j]),sum(bracket[pred,j]))
    for j in (1,2,3):
        print('  individual minus',METHODS[j],'MAE, bracket',s.mean(abs(v[:,0,1,0])-abs(v[:,j,1,0])),
              s.mean(bracket[:,0].astype(float)-bracket[:,j]))
    print('  pooled ±.10 G and A',*[s.mean(u) for u in contrasts(z['narrow']).reshape(len(pred),4).T])
    print('  max matching residual',z['err'].max())
    a = contrasts(z['ctrl'])
    for j,name in enumerate(CONTROL):
        print('  ',name,'G A lift G vs ordinary / c0',s.mean(a[:,j,0]),s.mean(a[:,j,1]),
              s.ratio(a[:,j,0]-a[:,0,0],a[:,1,0]-a[:,0,0]))

if __name__ == '__main__':
    run(int(sys.argv[1]))
