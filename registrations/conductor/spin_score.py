from spin_batch import *
from functools import cache
@cache
def draw(n):
    r=np.random.default_rng(868799).integers(n,size=(20000,n))
    return np.vstack([np.ones(n),[np.bincount(k,minlength=n) for k in r]])/n
def avg(x):return draw(len(x))@x.reshape(len(x),-1).mean(1)
def band(q):
    if not np.isfinite(q).all():return 'undefined'
    a,b=np.quantile(q[1:],[.025,.975])
    return f'{q[0]:.5f}[{a:.5f},{b:.5f}]'
def ci(x):return band(avg(x))
def ratio(a,b):
    with np.errstate(invalid='ignore',divide='ignore'):return avg(a)/avg(b)
tests=[]
def verify(name,v,bound):
    lo,hi=bound if isinstance(bound,tuple) else (bound,np.inf)
    a,b=np.quantile(v[1:],[.025,.975])
    tests.append((name,bound,band(v),'PASS' if a>lo and b<hi else 'MISS'))
def check(name,x,bound):verify(name,avg(x),bound)
def shrink(a):
    return a.reshape(len(a),-1).mean(1)
def score_phase(x,group):
    B=np.stack([target(s)[0] for s in group])
    nr=np.stack([target(s)[1] for s in group])
    raw=x['diagnostic'][:,:,0]
    goal=np.array([2,3,4])
    h=x['rho']
    print('W',h.shape,'largest eig mismatch',abs(x['diagnostic'][:,:,-2:]).max(),'angle/turn',raw.mean(0),'spread',raw.std(0))
    check('P1 raw',np.rint(raw)==goal,.9)
    check('P1 peak',h[:,:,0].argmax(2)+1==goal,.9)
    print('no complex pair',np.count_nonzero(raw==0),'norm change',x['diagnostic'].mean((0,1))[1:3])
    flow={k:x[k] for k in flow_controls}
    def motion(a):return (a-np.roll(a,-1,1))[...,16:272]
    y=motion(x['body'][:,1:])
    hit=lambda p,q:.5+.5*np.sign(p)*np.sign(q)
    t={k:hit(motion(v),y) for k,v in flow.items()}
    for k,w in t.items():
        print(k,'sign',ci(w[:,:,0]),ci(w[:,:,1]),'RMS error',np.sqrt(((motion(flow[k])-y)**2).mean((0,1,3))))
    check('P1 sign512',t['soft'][:,:,0],.83);check('P1 sign1024',t['soft'][:,:,1],.705)
    check('P1 hard512',t['soft'][:,:,0]-t['native'][:,:,0],.04)
    for k,z in [('exchange',.12),('fixed',.07),('linear',.004)]:
        check('P1 '+k,t['soft'][:,:,1]-t[k][:,:,1],z)
    old=B[:,1:4]
    actual=partition_score(x['z'][:,:,0,2])
    check('P1 original',actual==old,.90)
    print('old exact',ci((actual==old).all(-1)))
    mask=x['z'][:,:,1:3]
    values=np.concatenate([x['score'],x['controls']],3)
    preds=partition_score(values)
    names=('quadratic','linear','half','raw','clock','old')
    print('P2 full steps')
    for i in [1,3,5,7,9]:
        print(arms[i],'J(S)',ci(direction(h,i)))
        for j,k in enumerate(['class mean contrast','binary sign','actual top label']):
            a=partition_score(x['z'][:,:,i:i+2,j])
            u=(a[...,None,:]==preds[:,:,i:i+2])
            print(k,'per-site and exact',u.mean((0,1,2,4)).round(4),u.all(-1).mean((0,1,2)).round(4))
            if i==1 and j==2:
                check('P2 sites',u[...,0,:],.87)
                check('P2 all10',u[...,0,:].all(-1),.40)
                for l,bar in [(5,.25),(4,.045),(3,.04),(2,.035)]:
                    check('P2 sites vs '+names[l],u[...,0,:].astype(float)-u[...,l,:],bar)
                print('vs linear',ci(u[...,0,:].astype(float)-u[...,1,:]))
                print('sites changed',ci(a!=old[:,:,None]))
                new=a!=old[:,:,None]
                forecast=preds[:,:,1:3,0]!=old[:,:,None]
                print('changed recall, precision',band(ratio(new&forecast,new)),band(ratio(new&forecast,forecast)))
    J={i:direction(h,i) for i in [1,3,5,7,9]}
    check('P2 strength',J[1],.43)
    for i,t in [(3,.32),(5,.32),(7,.10)]:check('P2 vs '+arms[i],J[1]-J[i],t)
    check('P2 half vs sham',J[7]-J[9],.13)
    err=[np.sqrt(avg((x['hidden'][:,:,:,j]-h)**2)) for j in [0,1]]
    print('S rmse all',*map(band,err))
    verify('P2 S RMSE',-err[0],-.055);verify('P2 S RMSE gain',err[1]-err[0],.06)
def exact(y,p):
    # axes start, task, 2, input
    same=y==p
    change=y[:,:,0]!=y[:,:,1];guess=p[:,:,0]!=p[:,:,1]
    match=same.all(2)&change
    return avg(same),ratio(match,change),ratio(match,guess),avg(change),avg(guess)
def show(name,y,p):
    v=exact(y,p)
    print(name,*map(band,v))
    return v
def decision(z,group,x):
    y=x.argsort(1)[:,-2]
    print('J behavioral by angle: full, scrambled, radial, half, scrambled half')
    scores=hits(z['choices'],x,group)
    allj=[]
    for i,k in enumerate(['actual','independent','forecast']):
        for j,t in enumerate(stages):
            q=scores[:,i,:,:,j]
            vals=[direction(q,l) for l in [1,3,5,7,9]]
            print(k,t,*[ci(v) for v in vals])
            if j==2:allj.append(vals)
    obs,rep,pred=allj
    check('P3 J64',obs[0],.07)
    for i,t in [(1,.055),(2,.055),(3,.020)]:check('P3 J64 vs '+arms[2*i+1],obs[0]-obs[i],t)
    check('P3 half',obs[3]-obs[4],.025)
    check('P3 repeat',rep[0],.065)
    check('P3 calibration',pred[0]-obs[0],(-.020,.020))
    print('hits, exact recall, precision, changed, forecast changed; conditional pooled')
    for j,t in enumerate(stages):
        a,r,p=z['choices'][:,:,:,1:3,j].transpose(1,0,2,3,4)
        full=show(f'forecast {t}',a,p)
        show(f'repeat {t}',a,r)
        print('native accuracy actual forecast repeat',ci(a==y),ci(p==y),ci(r==y),'error fidelity',band(ratio((p==a)&(a!=y),a!=y)))
    verify('P3 individual',full[0],.645);verify('P3 joint',full[1],.38)
    show('old readout',a,z['win'][:,:,1:3])
    copy=np.repeat(z['choices'][:,2,:,0:1,-1],2,axis=2)
    show('copy no turn',a,copy)
    lock=z['locked'];prop=z['proposed']
    for k,r0 in enumerate(['plain','whiten','linear','forecast no a','forecast no R','forecast no body','undo a','undo R','undo body']):
        show(r0,a,z['other'][:,k])
    changes=[]
    for k,name in enumerate(['a','R','aR']):
        v=lock[:,k];q=prop[:,k]
        ch=v!=a;changes.append(ch)
        J=direction(hits(v,x,group),0)
        print('lock',name,'J',ci(J),'accuracy',ci(v==y),'changes',ci(ch),'forecast J',ci(direction(hits(q,x,group),0)))
        show('forecast for lock',v,q)
        d=show('freeze vs true',a,v)
        est=show('freeze forecast vs true',a,q)
        print('acute undo vs lock',ci(z['other'][:,6+k]==v))
        match=ch&(q==v)&(p==a)
        print('lock joint',band(ratio(match,ch)),band(ratio(match,q!=p)))
        if k==2:
            verify('P3 gain vs head',full[0]-est[0],.17)
            verify('P3 joint gain vs head',full[1]-est[1],.20)
            check('P4 frozen J',J,.05);check('P4 frozen changes',ch,.40)
        if k==1:
            check('P4 R changes',ch,.36);check('P4 R vs input',ch.astype(float)-changes[0],.20)
            check('P4 R accuracy',(a==y).astype(float)-(v==y),.007)
            verify('P4 R joint',ratio(match,ch),.28)
    for j,k in enumerate(['input','recurrent','readout']):
        sl=[slice(0,16),slice(16,272),slice(272,None)][j]
        v=z['v'][:, :,1:3].astype('f').astype(float)
        v[...,272:]=0
        u=z['a'][:,:,1:3,-1]-v
        w=z['new'][:,:,1:3,-1]-v
        print(k,'actual RMS L2',band(np.sqrt(avg((u[...,sl]**2).sum(-1)))),'sign',ci(.5+.5*np.sign(u[...,sl])*np.sign(w[...,sl])),
             'relative SSE',band(ratio((u[...,sl]-w[...,sl])**2,u[...,sl]**2)))
def read_all(group):
    rows=[]
    for s in group:
        d={}
        for tag in ('init','body','edit','train','eval'):
            x=np.load(rot/f'{tag}-{s}.npz')
            for k in x:
                key=k
                if k=='linear' and tag=='edit':continue
                if k=='b':continue
                d[key]=x[k]
        rows.append(d)
    return {k:np.stack([v[k] for v in rows]) for k in rows[0]}
def main(devmode):
    group=range(5,6) if devmode else testgroup
    x=panelset(866641)[:2048] if devmode else panelset(868700)
    z=read_all(group)
    score_phase(z,group)
    decision(z,group,x)
    print('checks',len(tests),'passed',sum(v[-1]=='PASS' for v in tests))
    for v in tests:print('primary',*v)
if __name__=='__main__':main(sys.argv[1]=='dev')
