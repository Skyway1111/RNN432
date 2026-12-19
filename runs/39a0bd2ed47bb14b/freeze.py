"""Build and hash forecasts before the corresponding outcomes."""
from acquire import (ACTIVE,ARMS,AFTER,CUT,MID,END,BLOCK,TOTAL,FIRST,HERE,CACHE,saved,digest)
from risk import *
from probe import analyse,make,strength,probe
from collections import OrderedDict

ALG = list(MODELS).index('mechanistic')
GRID = list(ACTIVE[3:])+[END]
CASES = [('N','R'),('S','R'),('B','R'),('H','G'),('Z','A'),('L','M'),('U','R'),('V','R')]
OUT = 'Y fixed qlog V six acc pair HH Jauto HL'.split()


def validate_dev(path):
    with np.load(path) as z:
        d = dict(z)
    assert len(d['x'])==64 and np.isfinite(d['x']).all()
    a = previous()
    np.testing.assert_allclose(d['x'][:,0],np.log1p(old(a[:,1])))
    return d


def causal_matrix(v):
    return np.stack([v[:,ARMS.index(a)]-v[:,ARMS.index(b)] for a,b in CASES],axis=1)


def development():
    d = validate_dev(CACHE/'devpred.npz')
    natural = previous()
    y = np.array([old(w[[2,3,4,5,6,7,15]]) for w in natural])
    acq = saved('archive',813000,'w')[:,:,-1]
    panel = make(1711005,1024,8192)
    rows = []
    for variants,ix in zip(acq,d['sites']):
        arm = []
        for w in variants:
            rr = {**strength(w,ix),**analyse(w,ix,panel)[0]}
            arm.append([rr[k] for k in OUT])
        rows.append(arm)
    V = np.array(rows)
    assert np.isfinite(V).all()
    # Development-only LOO rankings; the fresh regression uses all 64.
    Z = d['x']
    loo = []
    Y = np.log1p(y)
    for i in range(len(Z)):
        keep = np.arange(len(Z))!=i
        loo.append(all_fits(Z[keep],Y[keep],Z[[i]])[0])
    loo = np.array(loo)
    for i,k in enumerate(MODELS):
        print(k,'development LOO MSE at 32768 and 65536',((loo[:,i,-2:]-Y[:,-2:])**2).mean(0))
    risk = loo[:,ALG,-2]
    high = risk.argsort()[-13:]
    print('Development LOO high',813000+high,'not independent')
    print('resampled treatment arms at 32768 in order',OUT)
    for k,a in enumerate(ARMS):
        print(a,'all',*V[:,k].mean(0).round(5),'LOO high',*V[high,k].mean(0).round(5))
    print('natural A>10 counts', (y>10).sum(0),'resampled N',(V[:,0,0]>np.log(11)).sum())
    print('archive target digest',digest(Z,y,V,loo))
    np.savez(CACHE/'targets.npz',x=Z,y=y,out=V,loo=loo)


def deploy(base,target):
    z = base['x']
    X,y = target['x'],target['y']
    effect = causal_matrix(target['out'])
    fitY = all_fits(X,np.log1p(y),z).clip(min=0)
    # Event probabilities for first crossing on the 4096 grid; END adds endpoint only.
    seen = np.maximum.accumulate(y>10,axis=1).astype(float)
    p = np.maximum.accumulate(all_fits(X,seen,z).clip(0,1),axis=-1)
    delta = all_fits(X,effect.reshape(len(X),-1),z).reshape(len(z),len(MODELS),len(CASES),len(OUT))
    pairs = match(z,fitY[:,ALG,-2])
    return dict(yhat=fitY,prob=p,delta=delta,pairs=pairs)


def summarize(data):
    ids = data['pairs']
    risk = data['yhat'][:,ALG]
    h = ids[:,0]
    for group,idx in [('all',np.arange(len(risk))),('high',h),('match',ids[:,1])]:
        print('Forecast',group,len(idx),'mean Y',*risk[idx].mean(0).round(6),
              'cross p',*data['prob'][idx,ALG].mean(0).round(5))
        for i,c in enumerate(CASES):
            print(''.join(c),*data['delta'][idx,ALG,i].mean(0).round(6))
    print('individuals seed, targets, A8, risk, p32, predicted first at P>=.5 (0=none), high flag, forecast Y N-R, S-R, forecast V S-R')
    for n,(ix,row,p,q,d) in enumerate(zip(data['sites'],data['x'],risk,data['prob'][:,ALG],data['delta'][:,ALG])):
        first = next((t for t,z in zip(GRID,q) if z>=.5),0)
        print(FIRST+n,*ix[:4],round(np.expm1(row[0]),5),round(p[-2],5),round(q[-2],5),
              first,int(n in h),round(d[0,0],5),round(d[1,0],5),round(d[1,3],5))


def precut(n):
    blocks = [saved('prefix',i) for i in range(FIRST,FIRST+n,BLOCK)]
    early = np.concatenate([b['w'][:,0,0] for b in blocks])
    cut = np.concatenate([b['state'][:,0] for b in blocks])
    for b in blocks:
        np.testing.assert_array_equal(b['w'][:,0,-1],b['state'][:,0,0])
    return cut,early


def primary(n):
    with np.load(CACHE/'targets.npz') as z:
        target = dict(z)
    cut,early = precut(n)
    assert cut.shape==(n,3,432)
    print('states, earlier W digest',digest(cut,early))
    raw = forecasts(cut,early)
    data = dict(**raw,**deploy(raw,target))
    assert all(np.isfinite(v).all() for v in data.values())
    signs = (cut[:,:1,:16]>0).sum(-1)
    print('positive cells at cut min max',signs.min(),signs.max())
    print('direct, sites, X, edges, all forecasts digest',digest(*(data[k] for k in ['direct','sites','x','edge'])),
          digest(*data.values()))
    summarize(data)
    out = CACHE/'pred.npz'
    assert not out.exists()
    np.savez(out,**data)


def precheck():
    d = validate_dev(CACHE/'devpred.npz')
    with np.load(CACHE/'targets.npz') as z:
        target = dict(z)
    out = deploy(d,target)
    assert np.isfinite(out['delta']).all()
    assert out['delta'].shape==(64,len(MODELS),len(CASES),len(OUT))
    np.testing.assert_allclose(out['yhat'][:,0],np.broadcast_to(np.log1p(target['y']).mean(0),(64,len(GRID))))
    # Verify the direct use forecast against the independent gate implementation.
    v = forecasts(np.load(CACHE/'original.npy')[:3],previous()[:3,0])
    for k in v:
        np.testing.assert_array_equal(v[k],d[k][:3])
    print('Regression, exact forecast regeneration, paired matching and clock control pass',digest(*out.values()))


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='dev':
        development()
    elif stage=='check':
        precheck()
    else:
        assert stage=='freeze'
        primary(TOTAL)
