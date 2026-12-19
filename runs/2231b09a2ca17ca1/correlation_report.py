"""Can the learner distinguish updates with identical marginal laws at every W?"""
from correlation import *
from assay import Panel,evaluate,slopes,ROLEKEYS
from crossing import KEYS,probe
from paired import display

ARMS=TYPES+('D','C','CD','DC')
TIMES=(512,4096,8192,65536)


def measure(n,repeat=False):
    base=2334000 if repeat else TEST
    if repeat:n=128
    parts=[]
    for g in range(0,n,GROUP):
        z=load(file('corr',g))
        q=load(file('main',g))
        ref=[MAIN.index(k) for k in ARMS[4:]]
        W=np.concatenate((z['w'][:,:,[STEPS.index(t) for t in TIMES]],
                          q['w'][:,ref][:,:,[TICKS.index(t) for t in TIMES]]),axis=1)
        moments=[MARKS.index(t) for t in (512,8192,65536)]
        M=np.concatenate((z['snap'],q['snap'][:,ref][:,:,moments]),axis=1)
        o=M[:,:,:,1,272:].reshape(GROUP,-1,3,10,16).astype(float)
        common=np.sqrt((o.mean(3)**2).mean(3)/np.maximum((o**2).mean((3,4)),1.e-30))
        raw,clamp,sens=[],[],[]
        for i,ws in enumerate(W):
            p=Panel([base+g+i,8],4096)
            v=np.array([[evaluate(unpack(w),p)[0] for w in arm] for arm in ws])
            rng=np.random.default_rng([base+g+i,9])
            x=rng.normal(size=(4096,10))
            x=x[x[:,:9].max(1)>0]
            rotation=rng.integers(1,10)
            gates=v[:,-1,ROLEKEYS.index('gate')]
            c=np.stack([probe(unpack(w),x,int(e),rotation) for w,e in zip(ws[:,-1],gates)])
            raw.append(v)
            clamp.append(c)
            sens.append([slopes(unpack(w),p) for w in ws[:,-1]])
        parts.append(dict(metrics=np.array(raw),probe=np.array(clamp),jac=np.array(sens),
                          common=common,early=W[:,:,0],end=W[:,:,-1]))
        print('mix score through',g+GROUP,'CPU',round(process_time(),2))
    out={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert all(np.isfinite(x).all() for x in out.values())
    if repeat:
        prev=load(ROOT/'corr_obs.npz')
        for k in ('common','early','end'):np.testing.assert_array_equal(out.pop(k),prev[k][:n])
    put(ROOT/('corr_repeat.npz' if repeat else 'corr_obs.npz'),arms=np.array(ARMS),
        steps=TIMES,keys=np.array(ROLEKEYS),probe_keys=np.array(KEYS),**out)


def report(repeat):
    z=load(ROOT/('corr_repeat.npz' if repeat else 'corr_obs.npz'))
    n=len(z['metrics'])
    t=Table(n,BOOT+6)
    np.testing.assert_array_equal(z['arms'],ARMS)
    print('cross-coordinate coupling n',n,'repeat',repeat)
    for k in ('hit','std','positive','pulse','self','wrong1','wrong3'):
        p=z['metrics'][:,:,:,ROLEKEYS.index(k)]
        print(k,'by steps',*TIMES)
        for name,x in zip(ARMS,p.mean(0)):print(name,x.round(6))
    print('clamp',*KEYS)
    for name,x in zip(ARMS,z['probe'].mean(0)):print(name,x.round(6))
    def take(a,k='hit',step=65536):
        j=ARMS.index(a)
        if k in ('elastic','share','gated','dominant','natural'):return z['probe'][:,j,KEYS.index(k)]
        return z['metrics'][:,j,TIMES.index(step),ROLEKEYS.index(k)]
    def diff(a,b,*pos):return take(a,*pos)-take(b,*pos)
    t.add('entry−global hit 512',diff('entry','global','hit',512),-.003,.003)
    t.add('entry−global hit 8192',diff('entry','global','hit',8192),upper=0)
    t.add('entry−CD hit 8192',diff('entry','CD','hit',8192),-.02,.02)
    t.add('entry−global score SD',diff('entry','global','std'),.6)
    t.add('entry−global concentration',diff('entry','global','elastic'),upper=-.02)
    t.add('entry−row score SD',diff('entry','row','std'),.1)
    t.add('column−row score SD',diff('column','row','std'),0)
    for key in ('std','elastic'):
        err=lambda a:abs(t.w@diff(a,'C',key))
        display(key+' entry group error − global vs C',err('entry')-err('global'),upper=0)
    for key,tol in [('hit',.012),('std',.45),('elastic',.03)]:
        t.add('global−D '+key,diff('global','D',key),-tol,tol)
    for name in TYPES:
        for k in ('hit','std','elastic','positive','self','gated','share','dominant','natural'):
            t.add(name+'−C '+k,diff(name,'C',k))
            if name!='global':t.add(name+'−global '+k,diff(name,'global',k))
        t.add(name+' raises SD over global',diff(name,'global','std')>0)
        for j,tie in enumerate(('12','23')):
            s=z['jac'][:,:,j,0]
            t.add(name+'−global slope '+tie,s[:,ARMS.index(name)]-s[:,0])
    t.report()
    if repeat:return
    for j,name in enumerate(ARMS):
        for k,step in enumerate((512,8192,65536)):
            lo,hi=-np.inf,np.inf
            if name in TYPES and k!=1:
                if name in ('global','column'):hi=.0001
                else:lo=.02
            t.add(f'{name} common m ratio {step}',z['common'][:,j,k],lo,hi)
        if j<4:
            d=z['early'][:,j].astype(float)
            t.ratio(f'512 {name} W MSE to D vs C',(d-z['early'][:,4])**2,(d-z['early'][:,5])**2,
                    upper=1 if name=='entry' else np.inf)
    t.report()


if __name__=='__main__':
    if sys.argv[1]=='report':
        report(False)
        report(True)
    else:measure(int(sys.argv[2]),sys.argv[1]=='repeat')
