"""Prospective coupled forecast, restricted training and selected-coordinate diagnostics."""
from coupled import *
from pack import parts
from measure import evaluate,panel,METRICS
from recount import logits,direct
from report import intervals

def acquire(rep,ks):
    z=read('coupledLock')
    print('forecast digest',digest(*z.values()))
    for k in ks:
        tic=monotonic()
        data=read(f'coupled{rep}_{k}')
        w=data['w']
        j=z['j'][k*GROUP:(k+1)*GROUP]
        vals=[]
        count=0
        err=0.
        for l,row in enumerate(w):
            i=k*GROUP+l
            x=panel([5477760,i])
            v=evaluate(row[-1],x,8192)
            vals.append(v)
            base=logits(row[-1,0],x).argmax(1)[:8192]
            checks=range(len(FULL)) if l==0 else (0,1,2,4,12)
            for arm in checks:
                zz=logits(row[-1,arm],x)
                direct0=direct(x,zz,8192,base,row[-1,arm])
                np.testing.assert_allclose(direct0,v[arm],atol=1e-8,rtol=1e-8)
                err=max(err,np.max(abs(direct0-v[arm])/(1+abs(direct0))))
                count+=1
        save(f'block{rep}_{k}',val=np.stack(vals),**parts(w,j),futureR=data['futureR'],probe=data['probe'],
             end=w[:,-1,[0,1,2,4,12]] if not rep else np.empty((GROUP,0)))
        print('unrounded recount',count,'max scaled',err,'elapsed',monotonic()-tic)

def package(rep):
    z=read('coupledLock')
    state=z.pop('s')
    if not rep:z['state']=state
    vals=[read(f'block{rep}_{k}') for k in range(N//GROUP)]
    z.update({k:np.concatenate([r[k] for r in vals]) for k in vals[0]})
    z.update(ids=FRESH+np.arange(N),arms=FULL,metrics=METRICS)
    np.testing.assert_allclose(z['pastN'],z['s'][:,0,0],rtol=1e-12,atol=1e-12)
    dest=HERE/f'coupling{rep}.npz'
    if dest.exists():
        with np.load(dest) as f:
            for k,v in z.items():
                np.testing.assert_array_equal(v,f[k],err_msg=k)
    else:
        np.savez_compressed(dest,**z)
    print('verified',dest.name,dest.stat().st_size,digest(*z.values()))

def show(rep):
    with np.load(HERE/f'coupling{rep}.npz') as f:z=dict(f)
    hi=z['s0']>=100
    a=list(z['arms']).index
    ci=list(z['metrics']).index
    def S(k,t=-1):return z['s'][:,t,a(k)]
    def Y(k,label):return z['val'][:,a(k),ci(label)]
    def gain(k):return S(k)-z['pastN']
    def gap(k):return S('N')-S(k)
    def via(k):
        o=z['last'][:,-1,a(k)]-z['last'][:,-1,0]
        return z['a'][:,-1,0]*o
    def avg(x):return x[hi].mean()
    n=gain('N')
    scalar=gap('scalar')
    np.testing.assert_allclose(scalar,via('scalar'),atol=1e-9)
    h=gap('H10')
    forecast=z['gap']
    f=.1*z['futureR'][:,0]
    past=.1*z['pastR'][:,0]
    err=(h-forecast)**2
    c=gain('adaptive')
    delta=Y('adaptive','hit')-Y('N','hit')
    dy=Y('adaptive','Y')-Y('N','Y')
    called=z['d']-forecast>0
    truth=gain('H10')>0
    r1=avg((f-scalar)**2)/avg(scalar**2)
    terms=[('1 .7 full minus scalar',.7*h-scalar,0),
           ('1 .2 scalar² minus MSE',.2*scalar**2-(f-scalar)**2,0),
           ('2 hidden minus readout',gap('hidden')-gap('readout'),2),
           ('2 receiver minus scalar',gap('receiver')-scalar,1),
           ('3 .6 prior scalar minus MSE',.6*(h-past)**2-err,0),
           ('3 past H10 sign',(truth==called).astype(float),.65),
           ('3 .5 native² minus MSE',.5*n**2-(n-z['d'])**2,0),
           ('4 .35 native minus coupled',.35*n-c,0),('4 .35 native plus coupled',.35*n+c,0),
           ('4 .6 rot² minus coupled²',.6*gain('rotate')**2-c**2,0),
           ('4 .8 H10² minus coupled²',.8*gain('H10')**2-c**2,0),
           ('4 iid coupled minus native',delta,-.005),('4 iid native minus coupled',-delta,-.005),
           ('4 Y coupled minus native',dy,-.01),('4 Y native minus coupled',-dy,-.01)]
    print('\nCOUPLING',rep,'new',len(hi),'high',sum(hi),'switched at observation',sum(z['index'][hi,0,0]!=z['j'][hi]))
    intervals([(*x,'high') for x in terms],hi,START+7903)
    print('coupled dose range and mean',np.quantile(z['dose'][hi,12],[0,.1,.5,.9,1]),avg(z['dose'][:,12]),'fallback',sum(forecast[hi]<=1))
    print('native gain forecast/actual',avg(z['d']),avg(n),'MSE rel zero',avg((n-z['d'])**2)/avg(n*n))
    print('H10 gap forecast vs actual, conditional scalar vs actual',avg(forecast),avg(h),avg(f),avg(scalar),'conditioned MSE rel',r1)
    print('H10 gap MSE vs past scalar, constant 10, past gain, prior H10 response, fitted constant',
          *[avg((t-h)**2) for t in (past,10,z['d'],forecast,avg(h))])
    print('H10 growth sign confusion rows actual 0/1 columns forecast 0/1')
    print(np.bincount(2*truth[hi]+called[hi],minlength=4).reshape(2,2))
    print('sign hits total and by sign, unconditional growth, past scalar, fixed 10, outcome-informed majority',
          sum(called[hi]==truth[hi]),sum(truth[hi]),sum((z['d'][hi]-.1*z['pastR'][hi,0]>0)==truth[hi]),
          sum((z['d'][hi]-10>0)==truth[hi]),max(sum(truth[hi]),sum(~truth[hi])))
    for mask,group in ((hi,'high'),(~hi,'low')):
        print(group,'arm gain gap 9only RMSgrowth nPositive | iid Y Hhit Ihit CE logRMS L D pair flip wrong')
        for k in FULL:
            cols=(gain(k),gap(k),via(k),Y(k,'hit'),Y(k,'Y'),Y(k,'Hhit'),Y(k,'Ihit'),
                  Y(k,'ce'),.5*np.log(Y(k,'L2')),Y(k,'D'),Y(k,'pair'),Y(k,'flip'),Y(k,'wrong'))
            s=[f'{t[mask].mean():.7g}' for t in cols]
            s.insert(3,f'{np.sqrt(np.mean(gain(k)[mask]**2)):.6g}')
            s.insert(4,str(sum(gain(k)[mask]>0)))
            print(f'{k:10}', *s)
    for label,x in [('gap error',forecast-h),('root',c),('iid diff',delta),('Y diff',dy),('receiver',gap('receiver')-scalar)]:
        ids=z['ids'][hi]
        v=x[hi]
        print(label,np.quantile(v,[0,.1,.5,.9,1]),'extremes',ids[v.argmin()],ids[v.argmax()],'trim abs 5',v[np.argsort(abs(v))[:-5]].mean())

if __name__=='__main__':
    mode,rep,*ks=sys.argv[1:]
    rep=int(rep)
    if mode=='score':acquire(rep,list(map(int,ks)) or range(N//GROUP))
    elif mode=='pack':package(rep)
    elif mode=='show':show(rep)
    else:raise ValueError(mode)
