"""New-cohort forecasts and actual live responses. Read locked predictions before outcomes."""
from pack import parts
from clock import ARMS,NEW,CNT,GROUP,GRID
from report import intervals
from measure import panel,evaluate,METRICS
from recount import direct,logits
from spec import *
from time import monotonic
import sys

def score(rep,parts0,recount=False):
    z=read('locked')
    print('forecast input digest',digest(*z.values()))
    for k in parts0:
        tic=monotonic()
        data=read(f'dose{rep}_{k}')
        w=data['w']
        j=z['j'][k*GROUP:(k+1)*GROUP]
        results=[]
        count=0
        err=0
        for r,row in enumerate(w):
            i=k*GROUP+r
            x=panel(NEW+600+400*rep+i)
            vals=[]
            for t in (-2,-1):
                q=evaluate(row[t],x,8192)
                if recount and t==-2:
                    base=logits(row[t,0],x).argmax(1)[:8192]
                    arms=range(len(ARMS)) if r==0 else (0,1,3,6,11)
                    for a in arms:
                        got=direct(x,logits(row[t,a],x),8192,base,row[t,a])
                        np.testing.assert_allclose(got,q[a],atol=1e-8,rtol=1e-8)
                        count+=1
                        err=max(err,np.max(abs(got-q[a])/(1+abs(got))))
                vals.append(q)
            results.append(np.stack(vals))
        print('recount',count,'metric max scaled error',err,'elapsed',monotonic()-tic)
        stats=parts(w,j)
        save(f'tally{rep}_{k}',val=np.stack(results),**stats,err=data['err'],
             x=data['x'],end=w[:,-2,[0,1,3,6]] if rep==0 else np.empty((GROUP,0)))

def package(rep):
    d=read('locked')
    z=dict(ids=NEW+np.arange(CNT),arms=ARMS,metrics=METRICS,
           **{k:d[k] for k in ('s0','slope','d','dose','j','response','agg')})
    obs=[read(f'tally{rep}_{k}') for k in range(CNT//GROUP)]
    z.update({k:np.concatenate([r[k] for r in obs]) for k in obs[0]})
    if rep==0:z['state']=d['s']
    dst=HERE/f'transition{rep}.npz'
    if dst.exists():
        with np.load(dst) as f:
            assert set(f.files)==set(z)
            for key,x in z.items():
                np.testing.assert_array_equal(x,f[key],err_msg=key)
    else:
        np.savez_compressed(dst,**z)
    print('packed',dst.name,dst.stat().st_size,digest(*z.values()))

def show(rep):
    with np.load(HERE/f'transition{rep}.npz') as q:
        z=dict(q)
    high=z['s0']>=100
    aa=list(z['arms']).index
    cc=list(z['metrics']).index
    def V(a,k,t=0):return z['val'][:,t,aa(a),cc(k)]
    def S(a,t=-2):return z['s'][:,t,aa(a)]
    def gain(a,t=-2):return S(a,t)-z['slope']
    def gap(a,t=-2):return S('N',t)-S(a,t)
    def avg(x):return x[high].mean()
    R,R0=z['response'].T
    u=z['dose'][:,aa('root')]
    d=z['d']
    native=gain('N')
    effect=gap('H10')
    first=d-.1*R
    actual=gain('H10')
    correct=((first>0)==(actual>0)).astype(float)
    err=(effect-.1*R)**2
    err0=(effect-.1*R0)**2
    delta=V('root','hit')-V('N','hit')
    dy=V('root','Y')-V('N','Y')
    terms=[('R1 .65MSE0 - MSE',.65*err0-err,0),
           ('R1 .80zero - MSE',.8*effect**2-err,0),
           ('R2 sign accuracy',correct,.65),
           ('R3 half gain',gain('half'),0),
           ('R3 negative double gain',-gain('double'),0),
           ('R3 half native minus root',.5*native-gain('root'),0),
           ('R3 half native plus root',.5*native+gain('root'),0),
           ('R3 .8 rotated MSE - root',.8*gain('rotate')**2-gain('root')**2,0),
           ('R4 iid root minus N',delta,-.005),('R4 iid N minus root',-delta,-.005),
           ('R4 Y root minus N',dy,-.01),('R4 Y N minus root',-dy,-.01),
           ('R5 .2E minus confident',.2*gap('E')-gap('confident'),0),
           ('R5 .1H effect - both',effect-gap('both'),5)]
    print('\nTRANSITION',rep,'N',len(d),'high',high.sum(),'switches before fork',
          (z['index'][high,0,0]!=z['j'][high]).sum(),'cap',sum(u[high]>=.349999),'zero',sum(u[high]==0))
    intervals([(*t,'high') for t in terms],high,START+7901)
    print('Forecast dose high p0/10/50/90/100',np.quantile(u[high],[0,.1,.5,.9,1]),'mean',avg(u))
    print('mean prior gain/native/+10% attenuation, response prediction, no curvature prediction',
          *[avg(t) for t in (d,native,effect,.1*R,.1*R0)])
    print('H10 squared errors response, raw, zero, oracle constant, prior gain only',
          *[avg(t) for t in (err,err0,effect**2,(effect-avg(effect))**2,(effect-d)**2)])
    print('H10 sign confusion rows actual 0/1 cols predicted 0/1')
    print(np.bincount(2*(actual[high]>0)+(first[high]>0),minlength=4).reshape(2,2))
    print('positive native / .1 / half / root / double',*[sum(gain(k)[high]>0) for k in ('N','H10','half','root','double')])
    print('actual root prediction signs vs rate-only, native gain, no feedback, best constant sign, earlier-only gain without future')
    print(*[avg((t>0)==(actual>0)) for t in (first,native,d-.1*R0,np.full(len(d),avg(actual>0)-.5),d)])
    print('max matched norm error',z['err'].max())
    for mask,name in ((high,'HIGH'),(~high,'LOW')):
        print(name,'arm | mean S gain +128 +1024 +8192 +release | gain rms | iid | Y | D | Hhit | Ihit | CE | logRMS L(H) | changed | wrong | Y release | iid release')
        for ar in z['arms']:
            cols=[gain(ar,k) for k in (1,2,3,4)]
            cols+= [V(ar,k) for k in ('hit','Y','D','Hhit','Ihit','ce')]
            cols+= [.5*np.log(V(ar,'L2')),V(ar,'flip'),V(ar,'wrong'),V(ar,'Y',1),V(ar,'hit',1)]
            out=[f'{a[mask].mean():.6g}' for a in cols]
            out.insert(4,f'{np.sqrt(np.mean(gain(ar)[mask]**2)):.6g}')
            print(f'{ar:11}',*out)
    for label,t in [('forecast error',.1*R-effect),('root gain',gain('root')),('root-N iid',delta),
                    ('root-N Y',dy),('matched root vs shifted',S('sham')-S('match'))]:
        x=t[high]
        ids=z['ids'][high]
        print(label,'min/p10/p50/p90/max',np.quantile(x,[0,.1,.5,.9,1]),'min/max ids',ids[x.argmin()],ids[x.argmax()],
              'drop 5 largest absolute',x[np.argsort(abs(x))[:-5]].mean())

if __name__=='__main__':
    cmd,rep,*args=sys.argv[1:]
    rep=int(rep)
    if cmd in ('score','recount'):
        score(rep,list(map(int,args)) or range(CNT//GROUP),cmd=='recount')
    elif cmd=='pack':
        package(rep)
    elif cmd=='show':
        show(rep)
    else:
        raise ValueError(cmd)
