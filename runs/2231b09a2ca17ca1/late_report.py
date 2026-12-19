"""Prospective retention and exceptions after returning to ordinary Gaussian training."""
from late import *
from assay import active,Panel,ROLEKEYS,DECISION
from crossover import score
from crossing import probe,KEYS
from paired import Table,signs
from time import process_time

N=192
REPEAT=64
CROSS=(CUT,131072,262144,524288,END)
DATES=(CUT,)+GRID


def predict():
    d=load(ROOT/'main_end.npz')
    v=d['w'][:N,[MAIN.index(a) for a in KEPT]]
    out=[]
    for i,ws in enumerate(v):
        x=np.random.default_rng([2328990,i]).normal(size=(8192,10))
        out.append([score(unpack(w),x) for w in ws])
    put(ROOT/'late_pred.npz',features=np.stack(out),arms=np.array(KEPT),steps=np.array([CUT]))


def acquire(n,repeat=False):
    if repeat:n=REPEAT
    data=load(ROOT/'main_end.npz')
    start=data['w'][:n,[MAIN.index(a) for a in KEPT]]
    rows=[]
    for g in range(0,n,GROUP):
        d=load(file('late',g))
        np.testing.assert_array_equal(d['steps'],GRID)
        rows.append(d)
    paths=np.concatenate([r['w'] for r in rows],axis=0)
    W=np.concatenate((start[:,:,None],paths),axis=2)
    if not repeat:
        put(ROOT/'late_end.npz',steps=np.array(DATES),arms=np.array(KEPT),w=W,
            draw=np.concatenate([r['x'] for r in rows]))
    obs,clamp=[],[]
    for i,steps in enumerate(W.transpose(0,2,1,3)):
        base=(2334000 if repeat else TEST)+i
        p=Panel([base,5],4096)
        q=Panel([base,5],16384)
        rng=np.random.default_rng([base,12])
        x=rng.normal(size=(4096,10))
        x=x[x[:,:9].max(1)>0]
        rotation=rng.integers(1,10)
        metrics=[]
        shifts=[]
        for t,w in zip(DATES,steps):
            z=active(w,q if t in (CUT,END) else p,KEPT)
            metrics.append(z)
            if t in CROSS:
                gates=z[:,ROLEKEYS.index('gate')]
                shifts.append([probe(unpack(v),x,int(e),rotation) for v,e in zip(w,gates)])
        obs.append(metrics)
        clamp.append(shifts)
        if (i+1)%32==0:print('long scores',i+1,'CPU',process_time())
    d=dict(metrics=np.stack(obs),probe=np.stack(clamp))
    assert all(np.isfinite(v).all() for v in d.values())
    put(ROOT/('late_repeat.npz' if repeat else 'late_obs.npz'),**d,steps=DATES,cross=CROSS,
        arms=np.array(KEPT),keys=np.array(ROLEKEYS+DECISION),probe_keys=np.array(KEYS))


if __name__=='__main__' and sys.argv[1] in ('forecast','score','repeat'):
    dict(forecast=predict,score=acquire,repeat=lambda:acquire(REPEAT,True))[sys.argv[1]](*map(int,sys.argv[2:]))


def report(repeat=False):
    from paired import display
    z=load(ROOT/('late_repeat.npz' if repeat else 'late_obs.npz'))
    pred=load(ROOT/'late_pred.npz')
    n=len(z['metrics'])
    np.testing.assert_array_equal(z['arms'],pred['arms'])
    np.testing.assert_array_equal(z['steps'],DATES)
    np.testing.assert_array_equal(z['cross'],CROSS)
    t=Table(n,BOOT+10)
    print('Ordinary suffix',n,'repeat',repeat,'arms',*KEPT)
    print('cut and terminal',*[key for key in z['keys'] if key!='sameA'])
    for k in (0,-1):
        for a,q in zip(KEPT,z['metrics'][:,k].mean(0)):
            print(DATES[k],a,np.delete(q,list(z['keys']).index('sameA')).round(6))
    print('terminal crossing',*KEYS)
    for a,q in zip(KEPT,z['probe'][:,-1].mean(0)):print(a,q.round(6))
    if repeat:
        obs=load(ROOT/'late_obs.npz')['metrics'][:n]
        for k in ('gate','positive','hit'):
            j=list(z['keys']).index(k)
            p,q=z['metrics'][:,-1,:,j],obs[:,-1,:,j]
            print('panel concordance/absolute difference',k,(p==q).mean(),abs(p-q).mean())
    def trace(key):
        return z['metrics'][:,:,:,list(z['keys']).index(key)]
    def probe_at(key):
        return z['probe'][:,:,:,KEYS.index(key)]
    raw={k:trace(k) for k in ROLEKEYS+DECISION}
    raw['log(SD)']=np.log(raw['std'])
    test={k:probe_at(k) for k in ('elastic','dominant','gated','share','natural','sham','below','above','gains','recruit')}
    test['cost']=.5*(test['below']+test['above'])
    test['specific']=test['cost']-test['sham']
    np.testing.assert_array_equal(probe_at('positive'),trace('positive')[:,[DATES.index(s) for s in CROSS]])
    i,j=[KEPT.index(k) for k in 'DC']
    def delta(v,a=i,b=j):return v[...,a]-v[...,b]
    print('course: age, mean hit D,C, change in hit, E+ and score SD, mismatch E sign / pulse+ / sender, clamp change, concentration change')
    for h,age in enumerate(DATES):
        hit=raw['hit'][:,h]
        print(age,np.round([hit[:,i].mean(),hit[:,j].mean(),
              *[delta(raw[k][:,h]).mean() for k in ('hit','positive','std')],
              *[(delta(raw[k][:,h])!=0).mean() for k in ('positive','pulseplus','sender')],
              *([delta(test[k][:,CROSS.index(age)]).mean() for k in ('cost','elastic')] if age in CROSS else [])],6))
    for a,b in [('D','C'),('N','C'),('D/C','C'),('D/C','D'),('N','D')]:
        first=a=='D' and b=='C'
        u,v=KEPT.index(a),KEPT.index(b)
        def contrast(x):return delta(x[:,-1],u,v)
        name=a+'−'+b+' '
        for k in ('hit','wrong1','wrong3','other','last2','last1','close1','close3','std','log(SD)','positive',
                  'pulse','self','threshold','inc'):
            bound={'hit':.015,'log(SD)':.12,'std':.12}.get(k,np.inf) if first else np.inf
            t.add(name+k,contrast(raw[k]),-bound,bound)
        for k in ('positive','gate','pulseplus','sender','incplus'):
            lo={'positive':.20,'pulseplus':.20,'sender':.50}.get(k,-np.inf) if first else -np.inf
            t.add(name+'different '+k,contrast(raw[k])!=0,lo)
        for k in ('elastic','cost','natural','share','specific','dominant','gated','gains','recruit'):
            bound=.05 if first and k=='elastic' else np.inf
            t.add(name+k,contrast(test[k]),-bound,bound)
        if b=='C':
            t.add(name+'disagree choice',1-raw['sameC'][:,-1,u])
            t.ratio(name+'both wrong | first wrong',raw['confC'][:,-1,u],1-raw['hit'][:,-1,u])
            t.ratio(name+'same wrong | both wrong',raw['Cwrong'][:,-1,u],raw['confC'][:,-1,u])
    for k,step in enumerate(CROSS):
        effect=delta(test['elastic'][:,k])
        t.add(f'{step} D−C concentration',effect)
        t.add(f'{step} concentration reduction from release',delta(test['elastic'][:,0])-effect,
              .01 if step==262144 else -np.inf)
    t.report()
    pair=[i,j]
    stay={key:(raw[key][:,0,pair]==raw[key][:,-1,pair]).astype(float) for key in ('positive','gate','pulseplus','sender','incplus')}
    for k,v in stay.items():t.add('D,C retention '+k,v,.8 if k=='pulseplus' else -np.inf)
    t.add('receiver vs sender retention',stay['pulseplus']-stay['sender'],.15)
    f=pred['features'][:n]
    forecasts=f[:,i]-f[:,j]
    r=delta(raw['positive'][:,-1])
    flips=r!=0
    forecast=forecasts[:,0]
    print('terminal E switches positive negative',int((r>0).sum()),int((r<0).sum()))
    for k,label in enumerate(('direct RMS','pulse','strength','spread','initial E','pulse sign','self')):
        t.ratio(label+' forecasts E switch',signs(forecasts[:,k],r)*flips,flips,.75 if k==0 else -np.inf)
    t.ratio('always positive among E switches',r>0,flips)
    t.ratio('direct advantage over always positive',(signs(forecast,r)-signs(1,r))*flips,flips,.10)
    same=flips&(forecasts[:,4]==0)
    t.ratio('direct among same release signs',signs(forecast,r)*same,same)
    cost=delta(test['cost'][:,-1])
    early=forecasts[:,4]!=0
    t.ratio('early E sign forecasts higher clamp cost',early*signs(forecasts[:,4],cost),early,.7)
    hit=delta(raw['hit'][:,-1])
    t.add('release hit forecasts terminal hit sign',signs(forecasts[:,11],hit),.55)
    t.add('absolute D−C hit gap',abs(hit))
    t.add('absolute D−C concentration gap',abs(delta(test['elastic'][:,-1])))
    t.report()
    p=raw['positive'][:,-1,pair]
    def group(x,mask):
        return (t.w@(mask*x).sum(1))/(t.w@mask.sum(1))
    for k in ('cost','specific','natural','share','dominant','elastic'):
        y=test[k][:,-1,pair]
        pos,neg=group(y,p),group(y,1-p)
        display('terminal E+ '+k,pos)
        display('terminal E− '+k,neg)
        display('terminal E+ minus E− '+k,pos-neg,.20 if k=='cost' else -np.inf)
    for name,d,q in [('E',forecast,r),('hit',forecasts[:,11],hit),('clamp',forecasts[:,4],cost)]:
        bad=np.flatnonzero(d*q<0)
        print(name,'wrong signs',len(bad),'worst missed forecasts',[(int(INIT+b),float(d[b]),float(q[b])) for b in bad[np.argsort((d*q)[bad])[:4]]])
    print('extreme gaps: init, cut direct, E change, cut and final hit gap, cost change')
    for b in np.r_[hit.argsort()[:3],hit.argsort()[-3:]]:
        print(INIT+b,[round(float(k),6) for k in (forecast[b],r[b],forecasts[b,11],hit[b],cost[b])])


if __name__=='__main__' and sys.argv[1]=='report':
    report()
    report(True)
