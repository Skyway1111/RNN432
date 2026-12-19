"""Exploratory challenge tests. Prespecified tests and thresholds remain in report.py."""
from study import *
from report import ALG,MODELS


def paired(d,q,active):
    groups = [('all',d.all,d.boot),('high',d.high,d.sub),('matched',d.match,d.sub)]
    print('Specificity, change in training function between whole trained models')
    for group,idx,b in groups:
        print('Group',group,len(idx))
        for ab in (['SR','VR','UR','BR','CB','CS','ZA','HG','RW'] if active else ['SR','BR','CS','ZA']):
            z = lambda key:q.pair(ab,key)[idx]
            obs = {k:z(k) for k in ('A10','Y','qlog','Yelse','V','allV','otherV','six','acc','HL')}
            for u,v in [('HL','LL'),('HL','LH'),('iidHL','iidLL'),('x9','old'),('six','acc')]:
                obs[u+'−'+v] = z(u)-z(v)
            b.rows({ab+' '+k:v for k,v in obs.items()})
        means = ['A10','Y','qlog','V','six','HL','LL','acc']
        for ab in ('SR','ZA','CS'):
            print('Distribution',ab,'median, 10% trimmed mean, positive fraction')
            for key in means:
                x = q.pair(ab,key)[idx]
                j = len(x)//10
                print(key,*np.round([np.median(x),np.sort(x)[j:-j].mean(),np.mean(x>0)],6))
        for ab in ('SR','CS'):
            x = q.pair(ab,'V')[idx]
            y = q.pair(ab,'six')[idx]
            print('V−six change correlation',ab,rho(x,y))
    print('Screening ties and sign changes')
    for arm in q.arms:
        print(arm,'A=0, sender changed sign, average negative fraction of 3, iid tie, structured tie',
              (q(arm,'A')==0).sum(),(q(arm,'positive')==0).sum(),
              *[round(float(q(arm,k).mean()),7) for k in ['neg','tie','tied']])
    # No future selection. The response is measured independently of eligibility.
    for name,scope in [('selected q8<.5',d.base('N','q')<.5),
                       ('selected q8<.1',d.base('N','q')<.1),
                       ('all Q8<.5',d.base('N','all')<.5),
                       ('A8<.5 and high',d.h&(d.base('N','A')<.5)),
                       ('all Q8<1 and high',d.h&(d.base('N','all')<1))]:
        print(name,scope.sum(),'of',d.n)
        if not scope.any():
            continue
        for ab in ['SR','CS','ZA']:
            for k in ['Y','qlog','V','six','acc']:
                x = q.pair(ab,k)
                d.boot.fraction(ab+' '+name+' '+k,scope*x,scope)


def independent(d):
    q = d.late
    names = list(MODELS)
    print('Same first 8192, independent batches X')
    for t,y in [(5,np.log1p(q.data['again'][:,0,-1,MOBILE.index('A')])),(6,q('X','Y'))]:
        pred = d.pred['yhat'][:,:,t]
        err = (pred-y[:,None])**2
        print('t',32768 if t==5 else 65536,'A>10 overall, high, matched',
              *[(y[ids]>np.log(11)).sum() for ids in [d.all,d.high,d.match]])
        d.gap('X high−rest Y',y)
        print('MSE for',*names)
        print(*err.mean(0).round(6))
        for name in ('clock','a','weight','noPressure'):
            d.boot.mean(name+' MSE minus mechanistic',err[:,names.index(name)]-err[:,ALG])
    h = d.high
    for arm in 'NX':
        hit = q(arm,'A')>10
        d.sub.mean('A>10 high '+arm,hit[h])
        d.boot.fraction('A>10 others '+arm,hit&~d.h,~d.h)
    u,v = [q(a,'A')>10 for a in 'NX']
    d.boot.fraction('P(X>10 | N>10)',u&v,u)
    d.boot.fraction('P(X>10 | N<=10)',~u&v,~u)


if __name__=='__main__':
    d = Study()
    paired(d,d.current,True)
    paired(d,d.late,False)
    independent(d)
