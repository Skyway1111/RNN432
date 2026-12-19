"""Forecast scoring and ordinary, untouched-first-state interventions."""
import numpy as np

from model import A,B,C,D,E,K,L,J,WARM,T0,moments
from record import EVENTS,eta
from predict import MODELS,DRAWS
from trial import NATURAL
from stats import row,cond,quantile,decision,decisions,bank,best_stump


def brier(risk,truth):
    return (risk[:,None].astype(float)-truth)**2


def forecasts(a,pred,v,f):
    t=a['stop']
    horizon=(WARM-t+1)[:,None]
    clocks=v['ne'][:,:,0]
    obs=f[:,:,:,1,0][:,:,0]
    t1,t2=clocks[:,:,0],clocks[:,:,1]
    hit=t1<horizon
    repeat=t2<horizon
    print('\nP1 untreated paths, all S from the cut, two independent streams')
    for j in range(2):
        print('stream',j+1,'n, T1, T2, sustain64, Y, C>0 at first',
              len(t),hit[:,j].sum(),repeat[:,j].sum(),(clocks[:,j,3]<horizon[:,0]).sum(),
              int(obs[:,j].sum()),(clocks[:,j,16]>0).sum())
    cond('P1 repeat | T1',repeat,hit,'>.25')
    cond('P1 sole | T1',1-obs,hit,'>.15')
    row('T1 predicts Y, rate correct',hit==obs)
    row('Both strict winners Y at W',obs)
    row('T1 frequency',hit)
    row('Repeat frequency',repeat)
    row('Between streams Y disagreement',obs[:,0]!=obs[:,1])
    row('Between streams repeat disagreement',repeat[:,0]!=repeat[:,1])
    row('Between streams |lag T1 difference|',abs(t1[:,0]-t1[:,1]))
    row('Between streams |lag T2 difference|',abs(t2[:,0]-t2[:,1]))
    row('A<0<D sign errors at W',((v['nw'][:,:,0,1,A]<0)&(v['nw'][:,:,0,1,D]>0))!=obs)
    for i,name in enumerate(EVENTS[:10]):
        r=clocks[:,:,i]
        print('clock',name,'attained',(r<horizon).sum(),'censored mean median',
              round(r.mean(),3),np.median(r))
    draws=pred['samples'][:,0,:DRAWS[0]]
    risk_y=(draws[:,:,-1]==3).mean(1)
    risk_r=(draws[:,:,1]<horizon).mean(1)
    lag=np.median(draws[:,:,:2],axis=1)
    p1,p2=lag.T
    for name,y,r in [('Y',obs,risk_y),('repeat',repeat,risk_r)]:
        row('P1 field Brier '+name,brier(r,y))
        row('P1 constant minus field Brier '+name,(y.astype(float)-y.mean())**2-brier(r,y),'>.015')
        row(name+' field / constant Brier',brier(r,y),den=(y.astype(float)-y.mean())**2)
        row(name+' estimated irreducible Brier',.5*(y[:,0]!=y[:,1]))
        row(name+' excess over irreducible',np.prod(r[:,None]-y,axis=1))
        row(name+' simulated forecast sampling variance',r*(1-r)/(len(draws[0])-1))
    err=abs(t1-p1[:,None])
    const=abs(t1-np.median(t1))
    row('P1 T1 MAE',err,'<350')
    row('P1 T2 MAE',abs(t2-p2[:,None]),'<650')
    row('P1 relative T1 MAE gain vs pooled median',const-err,'>.10',const)
    cond('T1 MAE among actual first arrivals',err,hit)
    cond('T2 MAE among actual second arrivals',abs(t2-p2[:,None]),repeat)
    cond('C>0 at actual first arrival',clocks[:,:,16]>0,hit)
    cond('C stays nonpositive from T1 through W',clocks[:,:,15]>=horizon,hit)
    cond('T1 to second entrance, observed',t2-t1,repeat)
    row('Paths with invalid negative-side sign premise',clocks[:,:,19]>0)
    row('A<0 steps with invalid sign premise',clocks[:,:,19],den=clocks[:,:,20])
    print('pooled constants repeat,Y,medianT1,medianT2',repeat.mean(),obs.mean(),np.median(t1),np.median(t2))
    print('forecast mean lag1,lag2, repeat,Y | Briers T1,T2,Y | lag1,lag2 MAE by method')
    for j,(name,n) in enumerate(zip(MODELS,DRAWS)):
        r=pred['samples'][:,j,:n]
        p=np.median(r[:,:,:2],axis=1)
        y=(r[:,:,-1]==3).mean(1)
        z=(r[:,:,1]<horizon).mean(1)
        h=(r[:,:,0]<horizon).mean(1)
        print(f'{name:10s}',n,np.r_[p.mean(0),z.mean(),y.mean(),brier(h,hit).mean(),
              brier(z,repeat).mean(),brier(y,obs).mean(),np.abs(p[:,None]-clocks[:,:,:2]).mean((0,1))])
        if j:
            row(name+'−field MAE T1',abs(p[:,0,None]-t1)-err)
            row(name+'−field Brier Y',brier(y,obs)-brier(risk_y,obs))
            row(name+'−field Brier repeat',brier(z,repeat)-brier(risk_r,repeat))
    print('Equal draw comparison, first four field draws vs four iid-batch simulations')
    n=DRAWS[MODELS.index('MC')]
    mc=pred['samples'][:,MODELS.index('MC'),:n]
    for label,y,metric in [('Y',obs,lambda a:a[:,:,-1]==3),
                           ('repeat',repeat,lambda a:a[:,:,1]<horizon)]:
        row('MC−field4 Brier '+label,brier(metric(mc).mean(1),y)-
            brier(metric(draws[:,:n]).mean(1),y))
        ref=brier(metric(mc).mean(1),y)
        for count in (1,2,4,8,12,24):
            row(f'{label} field{count} / MC4 Brier',
                brier(metric(draws[:,:count]).mean(1),y),den=ref)
    row('MC−field4 T1 MAE',abs(np.median(mc[:,:,0],1)[:,None]-t1)-
        abs(np.median(draws[:,:n,0],1)[:,None]-t1))
    print('Field clocks risk mean, observed, Brier, pooled constant, median lag MAE, mean-lag bias')
    for i in list(range(10))+[15]:
        x=draws[:,:,i]
        y=clocks[:,:,i]
        q=(x<horizon).mean(1)
        observed=y<horizon
        print(f'{EVENTS[i]:14s}',np.array([q.mean(),observed.mean(),brier(q,observed).mean(),
              observed.var(),np.abs(np.median(x,1)[:,None]-y).mean(),x.mean()-y.mean()]))
    for i in (10,11,12,13):
        r=draws[:,:,i].mean(1)
        y=clocks[:,:,i]
        print(EVENTS[i],'pred vs actual / MAE vs median',r.mean(),y.mean(),np.abs(r[:,None]-y).mean(),np.abs(y-np.median(y)).mean())
    for i in (0,1,7,8):
        print('time by',EVENTS[i],': horizon, forecast, observed, Brier')
        for h in (4,16,64,128,512,1024,2048,4096,8192):
            end=np.minimum(horizon-1,h)
            pred_h=(draws[:,:,i]<=end).mean(1)
            y=clocks[:,:,i]<=end
            print(h,np.round([pred_h.mean(),y.mean(),brier(pred_h,y).mean()],5))
    for name,y,r in [('Y',obs,risk_y),('repeat',repeat,risk_r)]:
        print(name,'calibration n, predicted, observed, successes')
        for index in range(5):
            mask=np.minimum((5*r).astype(int),4)==index
            if mask.any():
                print(mask.sum(),r[mask].mean(),y[mask].mean(),y[mask].sum())
    print('Rare high-confidence errors for Y and repeat, seed/forecast/truth means')
    for name,y,r in [('Y',obs,risk_y),('repeat',repeat,risk_r)]:
        err=np.abs(y.mean(1)-r)
        for i in np.argsort(-err)[:5]:
            print(name,a['seed'][i],r[i],y[i].mean())
    rivals(a,obs,repeat,t1,t2,risk_y,risk_r,lag)
    orders(pred['episodes'],v['episodes'],obs)


def rivals(a,obs,repeat,t1,t2,risk_y,risk_r,lag):
    w,m,v=a['z'].transpose(1,2,0)
    t=a['stop']
    n=WARM-t+1
    z=eta(t)*m[A]/np.sqrt(v[A]+1e-16)
    adv=9*z
    x=dict(clock=t,D=w[D],A=w[A],L=w[L],C=w[C],B=w[B],J=w[J],E=w[E],K=w[K],
           Kerror=w[K]+1+w[C]*w[A]/w[B],q=w[L]-2*w[A],logA=np.log(w[A]),
           logD=np.log(-w[D]),mAstep=z,mC=m[C],mA=m[A],logvA=np.log(v[A]),
           logvC=np.log(v[C]),logvD=np.log(v[D]),coast=w[A]-adv,late=a['late'])
    print('Simpler rivals. Stumps are optimistic, fitted and scored on the same data.')
    for name,y,r in [('Y',obs,risk_y),('repeat',repeat,risk_r)]:
        mse,pr,label=best_stump(x,y)
        print(name,label,'Brier',mse)
        row(name+' stump−field Brier',brier(pr,y)-brier(r,y))
    first=np.where(adv>w[A],np.log(np.clip(1-w[A]/np.maximum(adv,1e-12),1e-15,1))/np.log(.9),n)
    print('momentum-only coast T1 rate and MAE',np.mean(first<n),np.mean(abs(t1-first[:,None])))
    print('first-order constant velocity T1 MAE',abs(t1-np.minimum(n,w[A]/np.maximum(z,1e-15))[:,None]).mean())
    print('rule D>−.7 Y Brier',brier(w[D]>-.7,obs).mean())
    target=np.column_stack([u.mean(1) for u in (obs,repeat,t1,t2)])
    print('Five-fold rivals by start. Probability outputs clipped, times clipped to possible interval.')
    u=bank(np.stack(list(x.values()),1).astype(float),target)
    for lab,y in zip(('clock,D','linear','squares','12NN clock,D,A,L,C'),u):
        y[:,:2]=y[:,:2].clip(0,1)
        y[:,2:]=np.minimum(n[:,None],np.maximum(y[:,2:],1))
        print(lab,'Brier Y/rep MAE T1/T2',brier(y[:,0],obs).mean(),brier(y[:,1],repeat).mean(),
              abs(y[:,2,None]-t1).mean(),abs(y[:,3,None]-t2).mean())
        row(lab+'−field MAE T1',abs(y[:,2,None]-t1)-abs(lag[:,0,None]-t1))
        row(lab+'−field Brier Y',brier(y[:,0],obs)-brier(risk_y,obs))
        row(lab+'−field Brier repeat',brier(y[:,1],repeat)-brier(risk_r,repeat))


def orders(x,y,obs):
    print('First twelve excursions by ordinal. Pred vs actual entry / persists 64 / enters with C positive; joint persistence Brier')
    for j in range(y.shape[2]):
        a=x[:,:,j]
        b=y[:,:,j]
        get=lambda u: np.stack([u[:,:,1]>0,u[:,:,1]>=64,u[:,:,3]>0],-1)
        p=get(a).mean(1)
        o=get(b)
        print(j+1,p.mean(0),o.mean((0,1)),brier(p[:,1],o[:,:,1]).mean())
    print('Descriptive episode links by C,D signs, number, fraction with duration=1, >=64, still negative at W')
    active=y[:,:,:,1]>0
    for c,d in [(0,0),(1,0),(0,1),(1,1)]:
        mask=active&((y[:,:,:,3]>0)==c)&((y[:,:,:,4]>0)==d)
        rows=y[mask]
        if len(rows):
            print(c,d,len(rows),(rows[:,1]==1).mean(),(rows[:,1]>=64).mean(),rows[:,2].mean())
    for name,mask in [('negative C',active&(y[:,:,:,3]<0)),('positive C',active&(y[:,:,:,3]>0))]:
        row('P(duration>=64) '+name+' among first twelve',
            ((y[:,:,:,1]>=64)&mask).sum(2),den=mask.sum(2))
    print('These conditional associations do not establish causation. Later entries beyond 12 contribute to clock counts.')


def bounce(a,v):
    t=a['stop']
    n=WARM-t[:,None]
    clock=v['ne'][:,:,0]
    hit=clock[:,:,0]<n
    cond('P2 return in one update | enough follow-up',clock[:,:,14]==1,hit,'>.85')
    entry=v['snapshots'][:,:,1]
    cur=entry[hit]
    after=v['snapshots'][:,:,2][hit]
    age=(t[:,None]+clock[:,:,0])[hit]
    w,m,sq=cur.transpose(1,2,0)
    l=w[L]
    q=np.where(l<=-1,-(np.hypot(1,l)+l),np.where(l<=0,np.hypot(1,l)-np.sqrt(2)+(np.sqrt(2)-1)*l,
               (np.sqrt(2)-1)*(l-1)))/(4*np.sqrt(2*np.pi))
    g=-w[D]*q+w[C]*np.log(2)/(2*np.pi*w[B])
    rate=eta(age)
    def step(grad):
        den=np.sqrt((.999*sq[A]+.001*grad**2)/(1-.999**(age+1)))+1e-8
        return (1-.001*rate)*w[A]-rate*(.9*m[A]+.1*grad)/den
    approx=step(g)
    true=after[:,0,A]
    err=abs(approx-true)
    print('P2 conditional first bounce numerical check',len(age),'eligible',np.median(err),
          '<.006','PASS' if np.median(err)<.006 else 'MISS')
    quantile('First A after one update',true)
    quantile('Absolute bounce error',err)
    grad=(after[:,1,A]-.9*m[A])/.1
    polar=moments(cur[:,0],True)[0]
    print('First event premises violated B,E,J,ratio,D',[(w[B]<=0).sum(),(w[E]>=0).sum(),
          (w[J]>=0).sum(),(-w[A]*w[C]>w[B]).sum(),(w[D]>=0).sum()])
    for name,u in [('coast',0.),('own only',-w[D]*q),('reciprocal only',w[C]*np.log(2)/(2*np.pi*w[B])),
                   ('limit',g),('integral',polar[:,A]),('observed',grad)]:
        pred=step(u)
        print(name,'MAE sign-hit median',abs(true-pred).mean(),((true<0)==(pred<0)).mean(),np.median(abs(true-pred)))
    quantile('first median |polar cross| / |own|',abs(polar[:,8])/np.maximum(abs(polar[:,0]-polar[:,8]),1e-18))
    print('Q local sign, empirical and integral errors',
          (np.sign(-w[D]*q)==np.sign(grad)).mean(),abs(g-grad).mean(),abs(polar[:,A]-grad).mean())


def causes(a,pred,v,score):
    print('\nP2 native dependence, t before first entrance')
    h=(WARM-a['stop'])[:,None]
    b=v['bal']
    print('U accounting columns n, U0, Uend, decay, denominator, clock, local, velocity, residual, delayed path forcing')
    print('actual / predicted means',b.mean((0,1)),pred['balance'].mean((0,1)))
    print('max residual per update',b[:,:,8].max(),'U0<=0',(b[:,:,1]<=0).sum())
    row('P2 local positive and kinetic negative',(b[:,:,6]>0)&(b[:,:,7]<0),'>.85')
    for i in [6,7,9]:
        quantile('component/U0 on U0>0 '+str(i),b[:,:,i][b[:,:,1]>0]/b[:,:,1][b[:,:,1]>0])
    bounce(a,v)
    clocks=v['ne']
    print('Natural interventions, risk T1,T2, sustained64, mean censored T1,T2, num entrances, Y, force sum/L1/L2/peak')
    for i,name in enumerate(NATURAL):
        z=clocks[:,:,i]
        print(f'{name:10s}',np.r_[(z[:,:,0]<=h).mean(),(z[:,:,1]<=h).mean(),(z[:,:,3]<=h).mean(),
              z[:,:,0].mean(),z[:,:,1].mean(),z[:,:,10].mean(),score[:,:,i,1,0].mean(),
              v['force'][:,:,i].mean((0,1))])
    print('At W')
    decisions(NATURAL,score[:,:,:,1])
    row('P2 N−offPos first',(clocks[:,:,0,0]<=h).astype(int)-(clocks[:,:,2,0]<=h),'>.70')
    row('P2 offNeg−N repeat',(clocks[:,:,1,1]<=h).astype(int)-(clocks[:,:,0,1]<=h),'abs<.10')
    row('offNeg vs N repeat discordance',(clocks[:,:,1,1]<=h)!=(clocks[:,:,0,1]<=h))
    row('offNeg vs N Y discordance',score[:,:,1,1,0]!=score[:,:,0,1,0])
    row('offNeg vs N absolute T2 shift',abs(clocks[:,:,1,1]-clocks[:,:,0,1]))
    assert np.array_equal(clocks[:,:,0,0],clocks[:,:,1,0])
    for k,name in enumerate(NATURAL):
        if k:
            row(name+'−N bilateral W',score[:,:,k,1,0]-score[:,:,0,1,0])
        if name in ('offNeg','offPos','lag8'):
            continue
        rule=dict(lead8='>600 lo>350',N='>400',phase='',average='abs<350').get(name,'>350')
        row('P2 lag8−'+name+' mean T1',clocks[:,:,3,0]-clocks[:,:,k,0],rule)
    for model,arm in [('noNeg','offNeg'),('noPos','offPos'),('lag8','lag8'),('lead8','lead8')]:
        j=MODELS.index(model)
        i=NATURAL.index(arm)
        m=pred['samples'][:,j,:DRAWS[j]]
        k=pred['samples'][:,0,:DRAWS[0]]
        for t in (0,1):
            shift=m[:,:,t].mean(1)-k[:,:,t].mean(1)
            y=clocks[:,:,i,t]-clocks[:,:,0,t]
            print('Predicted / actual shift',MODELS[j],EVENTS[t],shift.mean(),y.mean(),'MAE',
                  abs(shift[:,None]-y).mean(),'vs zero',abs(y).mean())
