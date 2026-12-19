"""Hold the competing values and their order fixed, move a single crossing in time."""
from spec import *
from time import process_time
import sys

TIMES=(6,8,9,10)
FIELDS=('hit','loss','specific','restore','mid','below','above','shift','total','via','alone','rms','best','dispersion','margin_sham')


def sample(seed,n):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,9))
    k=x.argmax(1)
    ok=(k<min(TIMES)-1)&(x.max(1)>0)
    x,k=x[ok],k[ok]
    s,m=np.sort(x,1)[:,[-2,-1]].T
    return x,k,m,(m-s.clip(0))*.5,rng.integers(1,10)


def move(w,p,e):
    a,r,o=w
    x,k,m,gap,roll=p
    n=len(m)
    ii=np.arange(n)
    out=[]
    h=np.zeros((n,16))
    for t in range(1,11):
        if t in TIMES:
            z=h@r.T+m[:,None]*a
            rms=np.sqrt((z*z).mean(0))/abs(a)
            mid=z.clip(0)
            diff=gap[:,None]*a
            full=np.stack([(z-diff).clip(0),(z+diff).clip(0)])
            frozen=full.copy()
            frozen[:,:,e]=mid[:,e]
            alone=np.broadcast_to(mid,full.shape).copy()
            alone[:,:,e]=full[:,:,e]
            # All seven states share each suffix token. There are two sides per intervention.
            u=np.concatenate((full,frozen,alone,mid[None]))
            for val in x[:,t-1:].T:
                u=(u@r.T+val[:,None]*a).clip(0)
            logits=u@o.T
            truth=np.stack([np.full(n,t-1),k])
            def acc(v):return (v.argmax(-1)==truth).mean(1)
            def swing(v):
                margin=v[:,ii,k]-v[:,:,t-1]
                return (margin[1]-margin[0]).mean()
            raw=logits[:2]
            clamped=logits[2:4]
            saved=logits[4:6]
            dose=raw-clamped
            shuffle=raw-np.roll(dose,roll,axis=2)
            hit=acc(raw)
            loss=hit-acc(clamped)
            midscore=acc(logits[6:]).mean()
            out.append([hit.mean(),loss.mean(),(acc(shuffle)-acc(clamped)).mean(),acc(saved).mean()-midscore,midscore,
                        *loss,hit.mean()-acc(shuffle).mean(),swing(raw),swing(dose),swing(saved),rms[e],
                        float(rms.argmin()==e),dose.std(2).mean(),swing(raw-shuffle)])
        if t<10:h=(h@r.T+x[:,t-1,None]*a).clip(0)
    return np.stack(out)


def pilot():
    from crossover import score
    z=load(CACHE/'dev32_65536.npz')
    ids=[list(z['arms']).index(k) for k in 'NCD']
    out=[]
    sign=[]
    for i,ws in enumerate(z['w'][:,ids,-1]):
        x=np.random.default_rng([DEV+1901,i]).normal(size=(2048,10))
        p=sample([DEV+1902,i],2048)
        for v in ws:
            w=unpack(v)
            e=int(score(w,x)[9])
            out.append(move(w,p,e))
            sign.append(int(w[0][e]>0))
    z=np.stack(out)
    print('columns',*FIELDS)
    for s in [0,1]:
        sel=np.array(sign)==s
        print('polarity',s,sel.sum())
        for t,x in zip(TIMES,z[sel].mean(0)):print(t,x.round(5))
    print('CPU',process_time())


if __name__=='__main__' and sys.argv[1]=='pilot':pilot()


def acquire(repeat):
    from late import KEPT
    z=load(ROOT/('late_repeat.npz' if repeat else 'late_obs.npz'))
    data=load(ROOT/'late_end.npz')
    np.testing.assert_array_equal(data['arms'],KEPT)
    np.testing.assert_array_equal(z['keys'][:2],['hit','wrong1'])
    n=len(z['metrics'])
    pair=[KEPT.index(k) for k in 'DC']
    x=data['w'][:n,pair][:,:,[0,-1]]
    j=list(z['keys']).index('gate')
    E=z['metrics'][:,[0,-1]][:,:,pair,j].astype(int)
    s=z['metrics'][:,[0,-1]][:,:,pair,list(z['keys']).index('positive')]
    out=[]
    for i,row in enumerate(x):
        p=sample([2337600+i,int(repeat)],4096)
        out.append([[move(unpack(w),p,e) for w,e in zip(ws,es)] for ws,es in zip(row.transpose(1,0,2),E[i])])
        if (i+1)%32==0:print('delayed comparisons',i+1,'CPU',round(process_time(),2))
    v=np.stack(out)
    assert np.isfinite(v).all()
    np.testing.assert_allclose(v[:,:,:,-1,FIELDS.index('via')],v[:,:,:,-1,FIELDS.index('alone')],atol=1.e-11)
    np.testing.assert_allclose(v[:,:,:,:,FIELDS.index('loss')]-v[:,:,:,:,FIELDS.index('shift')],
                               v[:,:,:,:,FIELDS.index('specific')],atol=1.e-13)
    put(ROOT/('delay_repeat.npz' if repeat else 'delay_obs.npz'),data=v,positive=s,gate=E,
        steps=z['steps'][[0,-1]],times=TIMES,fields=FIELDS,arms=['D','C'])


def report(repeat):
    from paired import Table,display,signs
    from late import KEPT
    z=load(ROOT/('delay_repeat.npz' if repeat else 'delay_obs.npz'))
    n=len(z['data'])
    t=Table(n,BOOT+40)
    f=load(ROOT/'late_pred.npz')['features'][:n]
    pred=f[:,KEPT.index('D')]-f[:,KEPT.index('C')]
    print('Delayed crossing n',n,'repeat',repeat,*FIELDS)
    for h,age in enumerate(z['steps']):
        p=z['positive'][:,h]
        diff=p[:,0]-p[:,1]
        flip=diff!=0
        print('age, E+ and E−, switch counts',age,int(p.sum()),int((1-p).sum()),flip.sum())
        for s in (1,0):
            print('E polarity',s)
            for tm,row in zip(TIMES,z['data'][:,h][p==s].mean(0)):
                print(tm,row.round(5))
        def pooled(x,mask):return (t.w@(x*mask).sum(1))/(t.w@mask.sum(1))
        for d,age_x in enumerate(TIMES):
            for key in ('loss','restore','specific','best','hit','via'):
                y=z['data'][:,h,:,d,FIELDS.index(key)]
                gap=y[:,0]-y[:,1]
                label=f'{age} t{age_x} {key}'
                pos,neg=pooled(y,p),pooled(y,1-p)
                bound=.10 if key=='loss' and age_x==6 else .25 if key=='restore' and age_x==10 else -np.inf
                display(label+' E+ minus E−',pos-neg,bound)
                if age_x==6:
                    display(label+' E+',pos,{'restore':.18,'specific':.07}.get(key,-np.inf))
                    display(label+' E−',neg,upper=.05 if key=='restore' else np.inf)
                t.add(label+' D−C',gap)
                if key in ('restore','loss'):
                    t.ratio(label+' D−C same E sign',gap*~flip,~flip)
                    t.ratio(label+' E+ minus E− switches',gap*diff,flip)
                    t.ratio(label+' larger for E+ at switches',signs(diff,gap)*flip,flip,.80 if key=='restore' and age_x==6 else -np.inf)
                if key=='restore' and age_x==6:
                    pick=pred[:,4]!=0
                    for k,name in [(0,'RMS'),(1,'pulse'),(4,'sign')]:
                        t.ratio(label+' from release '+name,signs(pred[:,k],gap)*pick,pick,.70 if h and k==0 else -np.inf)
                    wrong=np.flatnonzero(flip&(diff*gap<=0))
                    print(label,'exceptions in sign switches',INIT+wrong)
                    flat=np.unravel_index(np.argmin(np.where(p,y,np.inf)),p.shape)
                    print('E+ weakest restore',int(INIT+flat[0]),'DC'[flat[1]],y[flat])
        t.report()


if __name__=='__main__' and sys.argv[1]!='pilot':
    if sys.argv[1]=='report':
        report(False)
        report(True)
    else:acquire(sys.argv[1]=='repeat')
