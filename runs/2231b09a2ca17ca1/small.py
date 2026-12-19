"""Independent starts, fixed forecasts and held Gaussian training at two inputs."""
from time import process_time
import sys

from intermit import *

NSMALL = 384
BATCH = 16


def combine(parts):
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


def acquire(initial,n):
    seeds = initial+np.arange(n)
    z = np.stack([next(overlap.checkpoints(int(s),[AGE])) for s in seeds])
    keep = np.array([overlap.eligible(s[0]) for s in z])
    print('starts',initial,n,'eligible',keep.sum(),'CPU',round(process_time(),2))
    return dict(seeds=seeds,start=z,keep=keep)


def make_pred(z,seed):
    w = z[:,0]
    try:
        a = predict_mc(z,seed,reps=64)
        assert all(np.isfinite(v).all() for v in a.values())
        a['valid'] = np.ones((len(z),len(RULES)),bool)
    except (ValueError,AssertionError,FloatingPointError,np.linalg.LinAlgError):
        if len(z)>1:
            return combine([make_pred(row[None],[*seed,i]) for i,row in enumerate(z)])
        print('MC fallback',seed)
        a = dict(w=np.tile(w[:,None,None],(1,len(RULES),len(TAPS),1)),
                 error=np.tile(sign_error(w)[:,None,None],(1,len(RULES),len(TAPS),1)),
                 center2=np.tile((overlap.solve(w)['cut']-[1,-1])[:,None,None]**2,(1,len(RULES),len(TAPS),1)),
                 v=np.tile(centers.pack(z,AGE)[2][:,None,None],(1,len(RULES),len(TAPS),1)),
                 clip=np.zeros((1,len(RULES),len(TAPS))),valid=np.zeros((1,len(RULES)),bool))
    for name,full in [('static',False),('normal',True)]:
        f = predict(z,full=full)
        for k in ['w','error','center2','valid']: a[f'{name}_{k}'] = f[k]
    return a


def forecast(cohort,seed):
    start = cohort['start'][cohort['keep']]
    predictions = []
    for i in range(0,len(start),BATCH):
        predictions.append(make_pred(start[i:i+BATCH],[seed,i]))
        if i%64==0: print('forecast',i,'CPU',round(process_time(),2))
    d = combine(predictions)
    print('forecasts complete, fallbacks MC/normal/static, max clip',*(int((~d[k+'valid']).sum()) for k in ['','normal_','static_']),d['clip'].max())
    return d


def run(cohort,n=None,stream=1):
    rows = []
    for i,(seed,state) in enumerate(zip(cohort['seeds'][cohort['keep']][:n],cohort['start'][cohort['keep']][:n])):
        path,st = fork(state,[int(seed),stream])
        d = measures(path)
        rows.append(dict(seed=seed,st=st,**d))
        if (i+1)%32==0: print('trained',i+1,'CPU',round(process_time(),2))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def numeric():
    from scipy.integrate import quad
    from scipy.special import expit
    for b in [0,.0001,.1,.5,1,2,4,10]:
        f = lambda z:expit(z+b)-(z>0)
        q = lambda z:.5*(f(z)+f(-z))**2
        calc = np.array([sum(quad(fun,l,h,epsabs=1.e-13,epsrel=1.e-13)[0] for l,h in [(-70,0),(0,70)])
                         for fun in [lambda z:f(z)**2,q]])
        want = [2*np.log(2*np.cosh(b/2))-1,b/np.tanh(b)-1 if b else 0]
        np.testing.assert_allclose(calc,want,atol=1.e-13,rtol=1.e-13)
        print('b, iid integral, pair integral, residual',b,*calc,max(abs(calc-want)))
    k = 2*quad(lambda z:(z*expit(-z))**2,0,np.inf,epsabs=1.e-13)[0]
    print('finite slope floor',k,'residual',abs(k-FLOOR))
    assert abs(k-FLOOR)<1.e-12


if __name__=='__main__':
    name = sys.argv[1]
    if name=='dev':
        numeric()
        d = acquire(DEV+800,8)
        f = forecast(d,DEV+711)
        q = run(d)
        print('dev shapes',q['st'].shape,f['w'].shape,'CPU',process_time())
        np.testing.assert_array_equal(q['st'][:,:,0,0].shape,f['w'][:,:,0].shape)
    if name=='forecast':
        d = acquire(SMALL,NSMALL)
        put(ROOT/'tiny_start.npz',**d)
        put(ROOT/'tiny_pred.npz',rules=np.array(RULES),steps=TAPS,**forecast(d,2333401))
    if name=='post':
        d = load(ROOT/'tiny_start.npz')
        f = load(ROOT/'tiny_pred.npz')
        assert f['valid'].shape==(d['keep'].sum(),len(RULES))
        q = run(d)
        put(ROOT/'tiny_post.npz',**q)
    if name in ('repeat','verify'):
        d = load(ROOT/'tiny_start.npz')
        q = load(ROOT/'tiny_post.npz')
        size = 12
        z = run(d,size)
        for k,u in z.items(): np.testing.assert_array_equal(u,q[k][:size])
        print('bitwise replay all arms/anchors',size,digest(*z.values()))
        if name=='repeat':
            put(ROOT/'tiny_repeat.npz',**run(d,64,2))
