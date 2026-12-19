"""Distribution of late lag power from the two earlier, unlabeled states."""
from landmark import *
from study import *

TARGETS = ('S','O','Q','M')
VT = [LAG.index(k) for k in TARGETS]
CORE = ('S','O','L','Q','M','M8')
METHODS = ('multi','core','single.S','single.O','single.L','single.Q','single.M',
           'winner','Rphase','Gphase','Ophase','ML','MO','OQ','XQ','runnerQ','single.M8','single.X8','single.runner8','single.raw','single.gated','headless','last','free','mean','early','copy')


def design(data,method):
    a,b = data['a'],data['b']
    if method in ('Rphase','Gphase','Ophase'):
        i = {'Rphase':7,'Gphase':8,'Ophase':1}[method]
        angle = np.deg2rad(data['bang'][...,i,None])*np.arange(10)
        z = abs(np.fft.rfft(np.cos(angle),axis=-1)[...,1:])**2
        z += abs(np.fft.rfft(np.sin(angle),axis=-1)[...,1:])**2
        z[...,-1] *= .5
        return (z/np.maximum(z.sum(-1,keepdims=True),1e-20))[...,None,:]
    if method.startswith('single.'):
        k = LAG.index(method.split('.')[1])
        return b[...,k:k+1,:]
    pairs = dict(winner=('M8','Q'),ML=('M8','L'),MO=('M8','O'),OQ=('O','Q'),
                 XQ=('X8','Q'),runnerQ=('runner8','Q'))
    if method in pairs:
        return b[...,[LAG.index(k) for k in pairs[method]],:]
    if method=='early':
        return a
    if method=='last':
        return b
    z = np.concatenate([a,b],-2)
    if method=='headless':
        cols = [k for k in LAG if k not in ('O','L','Q','last')]
    elif method=='core':
        cols = CORE
    else:
        return z
    idx = [LAG.index(k) for k in cols]
    return np.concatenate([a[...,idx,:],b[...,idx,:]],-2)


def design_matrix(v,free):
    if free:
        return v.reshape(len(v),-1)
    return np.moveaxis(v,-1,-2).reshape(-1,v.shape[-2])


def fit(data,method):
    free = method=='free'
    x,y = design(data,method),data['t'][:,VT]
    mean,base = x.mean(0),y.mean(0)
    sd = np.maximum(1e-6,x.std((0,2))[:,None])
    z = design_matrix((x-mean)/sd,free)
    v = design_matrix(y-base,free)
    reg = .02 if free else .005
    coef = np.linalg.solve(z.T@z+reg*len(z)*np.eye(z.shape[1]),z.T@v)
    if method=='mean':
        coef *= 0
    return mean,sd,base,coef


def apply(data,method,packed):
    free = method=='free'
    if method=='copy':
        return data['b'][...,VT,:]
    mean,sd,base,coef = packed
    x = design(data,method)
    v = (x-mean)/sd
    if free:
        out = (v.reshape(*v.shape[:-2],-1)@coef).reshape(*v.shape[:-2],*base.shape)
    else:
        out = np.einsum('...ij,ik->...kj',v,coef)
    z = np.maximum(base+out,0)
    return z/np.maximum(z.sum(-1,keepdims=True),1e-20)


def forecasts(data,cal):
    return {k:apply(data,k,fit(cal,k) if k!='copy' else None) for k in METHODS}


def qc():
    with np.load(WORK/'cal-1280.npz') as z:
        train,test = [{k:z[k][s] for k in ('a','b','t','bang')} for s in (slice(0,960),slice(960,None))]
    true = test['t'][:,VT]
    rows = forecasts(test,train)
    print('archived last 320 MSE vs mean across S,O,Q,M')
    denom = ((rows['mean']-true)**2).mean((0,2))
    for k,q in rows.items():
        print(k,(((q-true)**2).mean((0,2))/denom).round(4))
    coef = fit(train,'multi')[-1]
    print('coefficient rows 4096/8192',LAG,'columns',TARGETS)
    print(coef.round(5))


def data(dev,start,n):
    d = land(dev,start,n,'A')
    for i in range(start,start+n,BLOCK):
        sl = slice(i-start,i+BLOCK-start)
        write(path(dev,i,'land'),**{k:v[sl] for k,v in d.items()})
    return d


def freeze(dev,n):
    d = concat(dev,n,'land',['a','b','bang'])
    with np.load(HERE/'ref.npz') as z:
        cal = dict(z)
    pred = forecasts(d,cal)
    teacher = np.broadcast_to(cal['teacher'],pred['multi'].shape).copy()
    pred.update(teacher=teacher,exchange=np.roll(pred['multi'],-1,axis=0),
                native=np.broadcast_to(pred['multi'][:,:1],pred['multi'].shape))
    return pred


def development(n):
    z = concat(True,n,'scoreA2',['spec'])
    q = concat(True,n,'causal',['power'])
    true = np.stack([z['spec'][:,:,-1,0],z['spec'][:,:,-1,3],q['power'][:,:,0],
                     z['spec'][:,:,-1,2]],axis=-2)
    base = true.mean(0)
    for a in FULL[1:]:
        group = [i for i,k in enumerate(KEYS) if k[0]==a]
        if len(group)==4:
            for i,j in (group[:2],group[2:]):
                base[[i,j]] = base[[i,j]].mean(0)
    with np.load(WORK/'cal-1280.npz') as z:
        ref = {k:z[k] for k in ['a','b','t','bang']}
    ref['teacher'] = base
    np.savez_compressed(HERE/'ref.npz',**ref)
    print('reference',sha(ref))
    pred = freeze(True,n)
    mean = ((pred['mean']-true)**2).mean((0,1,3))
    J = jstat(true[:,1:5])
    err = (J*J).mean(0)
    print('targets',TARGETS,'mean baseline MSE',mean,'J E mean',J.mean(0),'E J>0',(J>0).mean(0))
    for k,v in pred.items():
        j = jstat(v[:,1:5])
        print(k,'MSE vs mean',(((v-true)**2).mean((0,1,3))/mean).round(4),'paired E vs zero',
              (((j-J)**2).mean(0)/err).round(4),'paired signs',
              (.5+.5*np.sign(j)*np.sign(J)).mean(0).round(4))
    print('causal location after intervention')
    for a in REPEAT[1:]:
        group = [i for i,k in enumerate(KEYS) if k[0]==a]
        obs,guess = [jstat(u[:,group]) for u in (true,pred['multi'])]
        print(a,obs.mean(0).round(4),guess.mean(0).round(4),(obs.std(0)/np.sqrt(n)).round(4))


if __name__=='__main__':
    command = sys.argv[1]
    if command=='check':
        qc()
    elif command=='fit':
        development(int(sys.argv[2]))
    elif command=='freeze':
        d = freeze(False,N)
        write(WORK/'frozen.npz',**d)
    else:
        assert command in ('dev','held')
        start,n = map(int,sys.argv[2:])
        data(command=='dev',start,n)
