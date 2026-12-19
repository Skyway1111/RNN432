"""At 8192, cross only one layer within a paired E0/E2 learner."""
from bundle import *

START,WIDTH = 312,24
FORK = ('intact','crossR','crossO')
FIELDS = (slice(16,272),slice(272,None))


def splice(states):
    assert states.ndim==4 and states.shape[2:]==(3,432)
    pair = states[:,[1,3]]
    v = np.tile(pair,(1,3,1,1))
    for j,col in enumerate(FIELDS,1):
        u = v[:,2*j:2*j+2]
        u[:,:,0,col] = pair[:,::-1,0,col]
        check = u.copy()
        check[:,:,0,col] = pair[:,:,0,col]
        np.testing.assert_array_equal(check,pair)
        np.testing.assert_array_equal(u[:,:,0,col],pair[:,::-1,0,col])
    return v


def acquire():
    from train import Chain,resources
    tr = Chain(WIDTH,6)
    obs,panels = [],[]
    for i in range(START,N,WIDTH):
        t = monotonic()
        z = splice(concat(False,WIDTH,'A1',['s'],start=i)['s'])
        seed = 1889400+i-START
        if i==START:
            tr.start(z,8192,seed)
            tr.advance(1)
            assert tr.state().shape==z.shape
        tr.start(z,8192,seed)
        w,x = tr.frames(LATE)
        np.testing.assert_array_equal(tr.state()[:,:,0],w[:,:,-1])
        obs.append(w)
        panels.append(x)
        print(i,'seed',seed,'seconds',monotonic()-t,'digest',sha(dict(w=w,x=x)))
    resources()
    write_archive(HERE,'swapped',w=np.concatenate(obs),x=np.concatenate(panels))


def read(w,p,eta,cal):
    n = len(w)
    data = batch(w,p,True)
    u = data['answer'].astype(int)
    y = p[2]
    z = []
    for v in w.reshape(-1,432):
        z.append(response(v,cal,p,eta,None,None,full=False)['spec'])
    spec = np.stack(z).reshape(n,6,5)
    freq = np.empty_like(spec)
    for i in range(n):
        for h,c in enumerate(u[i]):
            d = np.bincount((c-y)%10,minlength=10)
            freq[i,h] = (PHASES@d-d[0])/max(1,len(y)-d[0])
    obs = np.stack([spec,data['spec'][:,:,0],data['spec'][:,:,3],freq],2)
    def exact(a,b):
        return np.stack([(a==b).mean((1,2)),((a==b)&(a!=y)).mean((1,2))],1)
    diff = []
    for k in (2,4):
        v = u[:,k:k+2]
        diff.append(exact(v,u[:,:2])-exact(v,u[:,1::-1]))
    return (np.stack([jstat(obs[:,k:k+2]) for k in (0,2,4)],1),
            data['task'][:,:,0].reshape(n,3,2).mean(2),np.stack(diff,1))


def statistic(t,age,res,x,pred,limits=False):
    a,y,d = res
    print('Age',age,'receiver-indexed J. Q,S,O,wrong, accuracy, forecast slope through origin, sign')
    for k,name in enumerate(FORK):
        lab = f'{age} {name} '
        for i,kind in enumerate(('Q','S','O','wrong')):
            t(lab+kind,a[:,k,i],.015 if limits and k==0 and i==0 else None)
        t(lab+'accuracy',y[:,k])
        b = a[:,k,0]
        t.ratio(lab+'slope',b*x,x*x,.30 if limits and k==0 else None)
        t(lab+'sign',.5+.5*np.sign(b*x))
        if k:
            t(lab+'accuracy change',y[:,k]-y[:,0])
            for i,h in enumerate(('all','wrong')):
                t(lab+'agreement receiver minus donor '+h,d[:,k-1,i])
        if limits:
            for j,v in enumerate([x,-x,pred[:,k]]):
                t.ratio(lab+'normalized MSE '+('receiver','donor','crossed')[j],(b-v)**2,b*b)
    contrast = a[:,2,0]-a[:,1,0]
    t('crossO minus crossR Q',contrast,0 if limits else None)
    t.ratio('crossO minus crossR slope',x*contrast,x*x,.20 if limits else None)
    t('crossO minus crossR agreement',d[:,1,0]-d[:,0,0],0 if limits else None)


def forecast_pair(w,stim,b):
    data = compute(w,stim)[0]
    np.testing.assert_array_equal(data[:,:2],b[:,[1,3]])
    with np.load(HERE/'ref.npz') as z:
        f = apply(dict(a=None,b=data),'winner',fit(z,'winner'))[:,:,2]
    g = np.stack([jstat(f[:,i:i+2]) for i in range(0,6,2)],1)
    return g


def seal():
    states = concat(False,N-START,'A1',['s'],start=START)['s']
    b = concat(False,N-START,'land',['b'],start=START)['b']
    w = splice(states)[:,:,0]
    g = forecast_pair(w,stimulus(CALIBRATION),b)
    with np.load(WORK/'frozen.npz') as z:
        np.testing.assert_array_equal(g[:,0],jstat(z['winner'][START:,[1,3],2]))
    write_archive(HERE,'crossforecast',g=g)
    print('predicted 65536 Q, intact / crossR / crossO',g.mean(0))
    delta = g[:,2]-g[:,1]
    print('expected difference and slope',delta.mean(),g[:,0]@delta/(g[:,0]@g[:,0]))


def score(dev,n):
    if dev:
        states = concat(True,n,'A1',['s'])['s']
        b = concat(True,n,'land',['b'])['b']
    else:
        weights = read_archive(HERE,'start')['mid'][START:START+n]
        states = np.zeros((*weights.shape[:2],3,432),dtype=weights.dtype)
        states[:,:,0] = weights
        b = read_archive(HERE,'predictors')['b'][START:START+n]
    print('Models',n,'start',0 if dev else START)
    w = splice(states)[:,:,0]
    t = Table()
    for k,col in zip(('R','O'),FIELDS):
        q = w[:,:2,col].astype(float)
        t(k+' relative movement',(np.linalg.norm(q-q[:,::-1],axis=-1)/np.linalg.norm(q,axis=-1)).mean(1))
    stim = stimulus(1899971 if dev else CALIBRATION)
    g = forecast_pair(w,stim,b)
    if not dev:
        np.testing.assert_array_equal(g,read_archive(HERE,'crossforecast')['g'][:n])
    for k,name in enumerate(FORK):
        t(name+' model',g[:,k])
    x = g[:,0]
    p,eta = evaluation(dev),noise(dev)
    rows = [(8192,w)]
    if not dev:
        wt = read_archive(HERE,'swapped')['w'][:n]
        rows += list(zip(LATE,wt.transpose(2,0,1,3)))
    for age,v in rows:
        stat = read(v,p,eta,stim[0])
        statistic(t,age,stat,x,g,age==END)
    if not dev:
        bounds = [r[-1] for r in t.records if r[-1] is not None]
        print('crossed layer strict bounds',sum(bounds),'of',len(bounds))


if __name__=='__main__':
    if sys.argv[1]=='seal':
        seal()
    elif sys.argv[1]=='train':
        from time import monotonic
        acquire()
    else:
        assert sys.argv[1] in ('dev','held')
        score(sys.argv[1]=='dev',int(sys.argv[2]))
