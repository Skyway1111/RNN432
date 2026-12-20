"""Raw counts are the authority. No fitting or pooling of models for prediction."""
import hashlib
import numpy as np
from design import D,ARMS,METHODS,EARLY,AGES
from blind import locked
from score import COUNT,EXTRA
from validate import FIELDS
from ratecheck import NAMES as PROJECTED
from price import NAMES as PRICED

CI=COUNT.index
MI=METHODS.index
AI=(FIELDS+EXTRA).index


def f(x):
    return ' '.join(f'{v:.7g}' for v in x)


def summaries(x,audit,weights):
    # Within learner errors of signed change are absolute AFTER the panel average.
    m=x[:,:,MI('min')]
    endpoint={}
    def add(key,values,threshold,over):
        endpoint[key]=(values,threshold,over)
    def ratio(num,den):
        return (weights@num)/(weights@den)
    for i in [0,1]:
        a=m[:,i]
        tag=ARMS[i]
        n=a[:,0]
        add(tag+' miss',ratio(a[:,2],n),.004,False)
        add(tag+' retained wrong',ratio(a[:,3],n-a[:,1]),.985,True)
        add(tag+' pulse miss',ratio(x[:,i,MI('pulse'),2],n),.01,False)
        add(tag+' one3 miss minus min',ratio(x[:,i,MI('one3'),2]-a[:,2],n),.005,True)
    add('clean share certified among bad signs',1-ratio(audit[:,0,7],audit[:,0,1]),.5,True)
    def f1(a):
        return ratio(2*a[:,15],a[:,13]+a[:,14])
    for i in [2,4]:
        a=m[:,i]
        tag=ARMS[i]
        add(tag+' ordered-pair F1',f1(a),.97,True)
        actual=(a[:,1]-m[:,0,1])/a[:,0]
        predicted=(a[:,4]-m[:,0,4])/a[:,0]
        add(tag+' MAE reduction vs zero',weights@(abs(actual)-abs(predicted-actual)),0,True)
        if i==2:
            add('cross F1 minus stale',f1(a)-f1(x[:,i,MI('stale')]),.01,True)
    return endpoint


def boot(x,a):
    n=len(x)
    w=np.random.default_rng(5644000).multinomial(n,np.ones(n)/n,20000)/n
    w=np.vstack((np.ones(n)/n,w))
    end=summaries(x.sum(1),a.sum(1),w)
    panels=[summaries(x[:,p],a[:,p],w[:1]) for p in range(2)]
    y=np.stack([z[0] for z in end.values()],1)
    se=y[1:].std(0,ddof=1)
    q=np.quantile(np.max(abs(y[1:]-y[0])/np.where(se>0,se,1.),1),.95)
    print('\nRegistered P1/P2/P3. 20k paired learner bootstrap simultaneous 95%, max standardized',round(q,5))
    print('Metric | pooled lower upper | panel 0,1 | target | judgement')
    for i,(key,(v,t,above)) in enumerate(end.items()):
        l,h=v[0]-q*se[i],v[0]+q*se[i]
        prediction=(l>t if above else h<t)
        miss=(h<t if above else l>t)
        print(key,'|',f([v[0],l,h]),'|',f([p[key][0][0] for p in panels]),'|',
              ('>' if above else '<')+str(t),'|','pass' if prediction else 'fail' if miss else 'unresolved')


def basic(c):
    n,ok,miss,kept,predict,fix,damage,nh,nm,nl,mh,mm,ml=c[:13]
    wrong=n-ok
    return [ok/n,predict/n,miss/n,kept/wrong,2*kept/(wrong+n-predict),fix/n,damage/n,mh/nh,mm/nm,ml/nl]


def output_decoders(c,r,e,b,full):
    y=c.sum((0,1)); risk=r.sum((0,1))
    print('Method | A Ahat miss retainedWrong wrongF1 wrongFixed hitBroken Hmiss Mmiss Lmiss | expected flags union observed z')
    for i,arm in enumerate(ARMS):
        if i>1 and not full: continue
        print(arm,'min-cut differs from old, differs from pulse, #knots [.001,.999]',f(risk[i,-3:]/y[i,0,0]))
        for j,name in enumerate(METHODS):
            if (i>=2 or not full) and name not in ('min','pulse','one3','one5','pack2','pack6','trio','stale'): continue
            if i==0 and name in ('sameUnit','stale'): continue
            count,union,var,obs=risk[i,4*j:4*j+4]
            n=y[i,j,0]
            print(name,'|',f(basic(y[i,j])),'|',f([count/n,union/n,obs/n,(obs-union)/var**.5 if var else 0]))
        print('Raw min counts',*y[i,0])
        per=c[:, :,i,0].sum(1)
        print('Learner quantiles 0,25,50,75,100 miss',f(np.percentile(per[:,2]/per[:,0],[0,25,50,75,100])),
              ' A',f(np.percentile(per[:,1]/per[:,0],[0,25,50,75,100])))
    print('x9/x10 rules. Clean only. A Ahat miss retainedWrong wrongF1 wrongFixed hitBroken Hmiss Mmiss Lmiss anyFlag')
    for name,v,flags in zip(EARLY,e.sum((0,1)),b.sum((0,1))):
        print(name,f(basic(v)+[flags/v[0]]))


def treatment(c,dose,full):
    print('Intervention | target order crossed, #crossings, #changed gates, RMS drive, RMS centered logits, ||dW||, recut')
    for arm,z in zip(ARMS,dose.sum((0,1))):
        n,cross,allcross,gates,drive,norm,weight,cut=z
        print(arm,f([cross/n,allcross/n,gates/n,(drive/n)**.5,(norm/n)**.5,weight/n,cut/n]))
    print('Effects | switch forecast pairF1 precision recall loss fix lossRecall fixRecall predictedLoss predictedFix ΔA predictedΔA within-start MAE noEditMAE signAccuracy')
    y=c.sum(1)
    for i in [1,2,3,4,5]:
        print(ARMS[i])
        for j,key in enumerate(METHODS):
            if key not in (('min','pulse','shared','one3','one5','one7','pack1','pack2','pack3','pack6','trio','stale','sameUnit') if full else ('min','stale')): continue
            a=y[:,i,j]
            sums=a.sum(0)
            n=sums[0]
            chg,pred,hits,lost,fix,hitl,hitf,pl,pf=sums[13:22]
            actual=(a[:,1]-y[:,0,j,1])/a[:,0]
            expected=(a[:,4]-y[:,0,j,4])/a[:,0]
            print(key,f([chg/n,pred/n,2*hits/(chg+pred),hits/pred,hits/chg,lost/n,fix/n,hitl/lost if lost else np.nan,
                         hitf/fix if fix else np.nan,pl/n,pf/n,actual.mean(),expected.mean(),
                         abs(actual-expected).mean(),abs(actual).mean(),(np.sign(actual)==np.sign(expected)).mean()]))


def conditional(a,full):
    print('Conditional mass | U miss A Ahat retainedWrong blunt unresolved fracRecov maxFalse '
          'sampleFalse excessSegments pieces mask9, z[U,miss,A] and q>.01,>.1 [frequency,share of miss], worst U,miss')
    for i,(key,raw) in enumerate(zip((*ARMS,'x9'),a.transpose(2,0,1,3))):
        z=raw.sum((0,1))
        n,union,miss,actual,predicted,kept,blunt,unresolved=z[:8]
        sample=x[:, :,i,0].sum((0,1)) if i<6 else early[:,:,2].sum((0,1))
        zs=[]
        if full:
            for obs,mean,var in zip((z[13],sample[2],sample[1]),(union,miss,actual),z[16:19]):
                zs.append((obs-mean)/np.sqrt(var) if var else 0)
        print(key,'|',f([union/n,miss/n,actual/n,predicted/n,kept/(n-actual),blunt/n,unresolved/n,
                         1-unresolved/union,raw[:,:,AI('maxFalse')].max(),z[AI('sampleFalse')],(z[9]-z[14])/n,z[14]/n,z[15]/n]),
              '|',f(zs),'|',f([z[AI('hiRisk')]/n,z[AI('hiRiskMass')]/miss,
                               z[AI('harsh')]/n,z[AI('harshMass')]/miss,raw[:,:,AI('worstUnion')].max(),raw[:,:,AI('worstMiss')].max()]))
    print('Conditional sweep prefixes/arm',int(a[:,:,0,0].sum().round()))


def rate():
    with np.load(D/'rates.npz') as z: results=z['scores']; timing=z['timing']
    print('\nExploratory conditional task integration at 65536. Same prefixes, no independent outer estimator claim.')
    print('Rule | A Ahat pooledBias learnerMAE learnerRMSE conditionalMAE conditionalRMSE max | ΔA MAE rms | within-learner fraction of Bernoulli variance left after native integration')
    for name,r in zip(PROJECTED,results.transpose(2,0,1,3)):
        raw=r.sum(1)
        n,p,t,ae,sq,bias,peak,t2,p2,delta,delta2=raw.T
        base=t/n
        frac=((t2/n-base**2)/(base*(1-base))).mean()
        print(name,'|',f([base.mean(),(p/n).mean(),(bias/n).mean(),abs(bias/n).mean(),np.mean((bias/n)**2)**.5,
                          (ae/n).mean(),(sq/n).mean()**.5,r[:,:,6].max()]),'|',f([(delta/n).mean(),(delta2/n).mean()**.5]),'|',round(frac,6))
    print('Price medians over first 8 new starts, each 7 repeats × 2048, process ns/prefix. Position 10 only after R h9, inputs in RAM.')
    print('Rule | active-fixed terms across sides | compile/save query/saved | compile and answer 1 8 64 | compile and integrate target')
    for name,z in zip(PRICED,np.median(timing,axis=0)):
        print(name,f(z))
    print('Timing min-max across starts, end-to-end one then integral ns')
    for name,t in zip(PRICED,timing.transpose(1,0,2)):
        print(name,f([t[:,3].min(),t[:,3].max(),t[:,-1].min(),t[:,-1].max()]))


if __name__=='__main__':
    jobs,w,manifest=locked()
    print('Run 4d6c0a16ef26f17b branch-transfer. Registration #2786. New learners only.')
    print('Each starts torch 5640000+j, PCG64 [5641000,j], B1024 az.learner.advance native FP32.')
    print('Held iid PCG64 [5642000,j,age,panel] 8192 float64; .004 all-weight noise [5643000,j]. No native scores before forecasts.')
    for file in ['weights.npz','primary.npz','lock.txt','rate_lock.txt','counts.npz','rates.npz']:
        print('SHA256',file,hashlib.sha256((D/file).read_bytes()).hexdigest())
    print('COUNT',COUNT)
    with np.load(D/'counts.npz') as raw:
        np.testing.assert_array_equal(raw['jobs'],jobs)
        for age in [65536,16384,1048576]:
            idx=jobs[:,1]==age
            if not idx.any(): continue
            x,risk,early,flags,dose,a=[raw[k][idx] for k in ['counts','risk','early','early_any','doses','audit']]
            print('\nAge',age,'n',idx.sum(),'IDs',jobs[idx,0].tolist())
            if age==65536: boot(x,a)
            output_decoders(x,risk,early,flags,age==65536)
            treatment(x,dose,age==65536)
            conditional(a,age!=16384)
    rate()
