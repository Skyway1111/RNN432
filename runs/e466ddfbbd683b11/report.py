"""Locked endpoints, comparisons and held-out checks. Bootstrap units are initializations."""
import sys
import numpy as np

from engine import WIDTHS,CACHE
from study import N,OTHER,CORE,GRID,SEED,MASKS,ACTIONS,FORECAST,PREFIX,RELEASE,key,load,digest
from score import NAMES,PAIRS,PARTS

NP=20000
INDEX={k:i for i,k in enumerate(NAMES)}
AGREEMENT={k:i for i,k in enumerate(PAIRS)}


def div(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=np.abs(b)>1e-14)


def line(title,d,threshold=None):
    if not np.isfinite(d).all():
        raise ValueError(title)
    low,high=np.quantile(d[1:],[.025,.975])
    decision='' if threshold is None else f' > {threshold:.4f} '+('PASS' if low>threshold else 'MISS')
    print(f'{title:56s} {d[0]: .7f} [{low: .7f},{high: .7f}]'+decision)
    return low>threshold if threshold is not None else None


def raw(title,v):
    print(title,*[f'{n:.6f}' for n in np.ravel(v)])


class Boot:
    def __init__(self,n,seed):
        rng=np.random.default_rng(seed)
        idx=rng.integers(n,size=(NP,n))
        self.w=np.vstack([np.ones(n),np.bincount((np.arange(NP)[:,None]*n+idx).ravel(),
                              minlength=NP*n).reshape(NP,n)])
        self.n=n

    def mean(self,z):
        return (self.w@z)/self.n

    def report(self,title,z,threshold=None):
        return line(title,self.mean(z),threshold)

    def ratio(self,title,a,b,threshold=None):
        p=div(self.mean(a),self.mean(b))
        return line(title,p,threshold)

    def halves(self,score,y):
        assert self.n%2==0
        ix=np.argsort(-score,kind='stable')
        w=self.w[:,ix]
        # Split the resampled cohort itself, including any duplicated draws on the boundary.
        left=self.n/2-np.cumsum(w,axis=1)
        coef=np.maximum(0,np.minimum(w,left+w))
        return 2*(2*(coef@y[ix])/self.n-self.mean(y))

    def loo(self,x,y):
        """Affine prediction, leave all copies of this seed out of the bootstrap fit."""
        w=self.w
        n=self.n
        a,b,c,d=(w@np.column_stack((x,y,x*x,x*y))).T
        result=[]
        for start in range(0,len(w),512):
            sl=slice(start,start+512)
            v=w[sl]
            k=n-v
            sx=a[sl,None]-v*x
            sy=b[sl,None]-v*y
            xx=c[sl,None]-v*(x*x)-sx*sx/k
            xy=d[sl,None]-v*(x*y)-sx*sy/k
            slope=np.divide(xy,xx,out=np.zeros_like(xy),where=xx>1e-12)
            residual=y-sy/k-slope*(x-sx/k)
            result.append((v*residual**2).sum(1)/n)
        return np.concatenate(result)


def col(data,metric):
    return data[...,INDEX[metric]]


def avg(z):
    return np.mean(z,axis=0)


def summary(x,b):
    def get(tag,metric='S'):
        return col(x[tag],metric)
    def diff(arm,metric='S'):
        return avg(get(arm+'+',metric)-get(arm+'-',metric))
    y=get('actual')
    pred=get('forecast')
    loss=b.mean(avg((pred-y)**2))
    def loo(val):
        return avg([b.loo(a,e) for a,e in zip(val,y)])
    def halves(val):
        return avg([b.halves(a,e) for a,e in zip(val,y)])
    model=loo(np.zeros_like(y))
    accuracy=loo(get('cut','acc'))
    roles=x['roles']
    a=x['agrforecast']
    print('\nPrimary endpoints. Mean and pointwise paired 95% percentile limits, no multiplicity control.')
    main=[
        line('P1 high vs low final-flip half, within width',halves(get('cut','flip')),.03),
        b.report('P1 d12 S',y[1],.13),
        b.report('P1 d12 minus d8 S',y[1]-y[0],.07),
        line('P2 S MSE fractional gain vs other-start width mean',1-loss/model,.25),
        line('P2 S MSE fractional gain vs LOO early accuracy',1-loss/accuracy,.05),
        b.ratio('P2 exact wrong answer on actual errors',avg(a[:,:,4]),avg(a[:,:,7]),.40),
        b.ratio('P2 H minus L share of actual T',avg(roles[:,:,0,1]-roles[:,:,1,1]),
                avg(get('actual','T')),.35),
        b.report('P3 H+ minus H- S',diff('H'),.04),
        b.report('P3 H+ minus H- accuracy',diff('H','acc'),.015),
        b.report('P3 H minus L signed effect S',diff('H')-diff('L'),.02)]
    print('Pass',sum(main),'of',len(main))
    print('\nSeparate predictions, held out; D and X use additional orthogonality constraints.')
    b.report('H+ minus unedited S',avg(get('H+')-y),.01)
    delta=get('H+')-get('H-')
    fp=get('predH+')-get('predH-')
    b.report('H signed S forecast, half ties',avg(.5+.5*np.sign(delta*fp)),.55)
    b.report('D+ minus D- S',diff('D'),.015)
    b.report('D+ minus X+ S',avg(get('D+')-get('X+')),.005)
    b.report('D minus v signed effect S',diff('D')-diff('v'),.005)
    b.report('D+ minus unedited S',avg(get('D+')-y),0.)
    print('\nCurrent scores vs forecast S by width, matched ranks, no additional fitting.')
    print('Controls other than field below use optimistic LOO affine recalibration except 4T>D raw.')
    scalar=x['scalar']
    controls=dict(balance=scalar[:,:,0],initial=scalar[:,:,6],switch=scalar[:,:,1],
                  normR=scalar[:,:,5],grad=scalar[:,:,2],S=get('cut'),acc=get('cut','acc'),
                  CE=-get('cut','ce'),flip=get('cut','flip'),T=get('cut','T'),
                  purity=get('cut','purity'),gain=scalar[:,:,3],field=pred)
    line('Other starts S RMSE',np.sqrt(model))
    line('Raw field S RMSE',np.sqrt(loss))
    line('4T>D S RMSE',np.sqrt(b.mean(avg((controls['gain']-y)**2))))
    for tag,u in controls.items():
        rel=loo(u)
        line(tag+' top half minus bottom half',halves(u))
        line(tag+' LOO S RMSE',np.sqrt(rel))
        line('field gain vs '+tag+' LOO',1-loss/rel)
    for j,d in enumerate(CORE):
        p='d'+str(d)+' '
        b.report(p+'early S',get('cut')[j])
        b.report(p+'early directional flip',get('cut','flip')[j])
        line(p+'early flip high minus low',b.halves(controls['flip'][j],y[j]))
        b.report(p+'actual S',y[j])
        b.report(p+'forecast S',pred[j])
        b.report(p+'mean absolute error',abs(y[j]-pred[j]))
        b.report(p+'actual S >.10',(y[j]>.10).astype(float))
        b.report(p+'S >.10 hit',((y[j]>.10)==(pred[j]>.10)).astype(float))
        b.report(p+'any complete answers',(y[j]>0.).astype(float))
        raw(p+'S percentiles 0/10/25/50/75/90/100',np.percentile(y[j],[0,10,25,50,75,90,100]))
        raw(p+'mean observed minus predicted, full metric vector',avg(x['actual'][j]-x['forecast'][j]))
        r=np.stack([x[k][j] for k in ('actual','forecast','fork','repeat')],axis=1)
        for label,q in zip(('end','field','fork','repeat'),r.mean(0)):
            raw(p+label,q)
        for target in ('actual','forecast','repeat'):
            m=avg(x[target][j])
            raw(p+target+' means S acc T D scale',m[[INDEX[k] for k in ('S','acc','T','demand','scale')]])
        print('Early history, actual and forecast curves. t followed by metric vector.')
        for t,r in zip((0,)+PREFIX[:-1],avg(x['history'][j])):
            raw(p+'early '+str(t),r)
        raw(p+'early 2048',avg(x['fork'][j]))
        for t,r in zip(GRID+(6144,8192),avg(x['path'][j])):
            raw(p+'true '+str(t),r)
        for t,r in zip(GRID,avg(x['unroll'][j])):
            raw(p+'pred '+str(t),r)
        def onset(path):
            a=np.column_stack([get('fork')[j],col(path[j,:,:len(GRID)],'S')])
            return np.where(a.max(1)>.10,(a>.10).argmax(1),a.shape[1])
        seen,guess=onset(x['path']),onset(x['unroll'])
        print(p+'onset bins t2048,2304,2560,3072,3584,4096,none. Rows actual, columns forecast')
        print(np.bincount(7*seen+guess,minlength=49).reshape(7,7))
        b.report(p+'onset same bin incl none',(seen==guess).astype(float))
        b.ratio(p+'onset same bin on crossings',((seen==guess)&(seen!=6)).astype(float),(seen!=6).astype(float))
        print(p+'when largest position 0,1,2: S, flip, acc, T, demand')
        for k,stage in enumerate(('fork','forecast','actual')):
            for axis,u in enumerate(avg(x['order'][j,:,k])):
                raw(p+stage+' '+str(axis),u)
        raw(p+'cut, field, true S acc flip between panels (abs mean diff)',
            np.abs(np.diff(x['panels'][j],axis=-1)).mean(0))
        print(p+'time substitution from 2048 to 4096',*PARTS)
        raw(p+'time',avg(x['cutswap'][j]))
        b.report(p+'growth from normalized triple signal',x['cutswap'][j,:,6])
        b.report(p+'growth from normalized demand',x['cutswap'][j,:,7])
    print('\nReceiver selections mask, cut T sum, actual T sum, forecast T sum, top-row overlap, oracle sum')
    for j,k in enumerate(MASKS):
        raw(k,roles[:,:,j].mean((0,1)))
        b.ratio(k+' share of mean terminal T',avg(roles[:,:,j,1]),avg(get('actual','T')))
        if j:
            b.report('H minus '+k+' true T',avg(roles[:,:,0,1]-roles[:,:,j,1]))
            b.report('H minus '+k+' top overlap',avg(roles[:,:,0,3]-roles[:,:,j,3]))
    print('\nChoices. Wrong recall counts same wrong class / all actual errors incl cases predicted right.')
    for tag in ('forecast','fork','repeat'):
        a=avg(x['agr'+tag])
        b.report(tag+' choice agreement',1-a[:,0])
        for label,j,k in [('wrong recall',4,7),('wrong precision',4,8),('error detection',9,7),
                          ('cube recall',10,11),('cube precision',10,12)]:
            b.ratio(tag+' '+label,a[:,j],a[:,k])
        for label,j,k in [('partner',5,0),('third',6,1)]:
            b.ratio(tag+' '+label+' recovery',a[:,j],avg(x['err'])[:,k])
    b.ratio('Always partner on actual errors',avg(x['err'])[:,0],avg(x['err'])[:,2])
    b.ratio('Always third on actual errors',avg(x['err'])[:,1],avg(x['err'])[:,2])



def bottlenecks(x,b):
    print('\nNecessary stages for P. Disjoint failure partition: at least one of four final pulses')
    print('wrong or tied; signs right but prefix offsets too large; candidate wins but A intrudes; success.')
    for j,d in enumerate(CORE):
        for phase,ref in (('1024',x['history'][j,:,2]),('2048',x['fork'][j]),
                          ('3072',x['path'][j,:,2]),('4096',x['actual'][j]),
                          ('6144',x['path'][j,:,-2]),('8192',x['path'][j,:,-1])):
            f,p,s=[col(ref,k) for k in ('flip','pair','S')]
            assert (f>=p).all() and (p>=s).all()
            raw(f'd{d} t{phase}',[1-f.mean(),(f-p).mean(),(p-s).mean(),s.mean()])
        c=x['cut'][j]
        u=col(c,'flip')
        y=col(x['actual'][j],'S')
        v=col(x['forecast'][j],'S')
        for name,z in (('cut flip',u),('unrolled',v),('accuracy',col(c,'acc'))):
            order=np.argsort(-z,kind='stable')
            raw(f'd{d} actual S in high to low {name} quintiles',y[order].reshape(5,-1).mean(1))
        r=col(x['actual'][j],'S')-col(x['repeat'][j],'S')
        b.report(f'd{d} repeat absolute S difference',abs(r))
        line(f'd{d} repeat vs field MSE gain',1-div(b.mean((v-y)**2),b.mean(r**2)))
        b.report(f'd{d} positive despite no sampled cube at fork',
                 ((col(x['fork'][j],'S')==0)&(y>0)).astype(float))
    for arm in ('H','D','X','L'):
        a,b0=x[arm+'+'],x[arm+'-']
        f,p,s=(avg(col(a-b0,k)) for k in ('flip','pair','S'))
        for label,r in (('pulse',f),('offset',p-f),('third',s-p)):
            b.report(arm+' +/- change in failure burden removed '+label,r)


def interventions(x,b):
    def get(tag,metric='S'):
        return col(x[tag],metric)
    def effects(arm):
        return x[arm+'+']-x[arm+'-']
    print('\nInterventions: true arm means over both widths, then paired differences.')
    print('Columns',*NAMES)
    raw('base',x['actual'].mean((0,1)))
    for arm in ACTIONS:
        for sign in '+-':
            raw(arm+sign,x[arm+sign].mean((0,1)))
    print('Metrics for all dose/receiver comparisons, sign-oriented +/- means.')
    for arm in ACTIONS:
        b.report(arm+' S difference',avg(col(effects(arm),'S')))
        b.report(arm+' accuracy difference',avg(col(effects(arm),'acc')))
        b.report(arm+' T difference',avg(col(effects(arm),'T')))
        b.report(arm+' demand difference',avg(col(effects(arm),'demand')))
        if arm in RELEASE or arm=='v':
            for metric in ('S','acc','T','demand','pair','flip','partner','third','ce','purity','surplus'):
                b.report(arm+' +/- '+metric,avg(col(effects(arm),metric)))
            for sign in '+-':
                for metric in ('S','acc','ce'):
                    b.report(arm+sign+' vs base '+metric,avg(get(arm+sign,metric)-get('actual',metric)))
            for j,d in enumerate(CORE):
                b.report(f'd{d} '+arm+' S',col(effects(arm)[j],'S'))
                b.report(f'd{d} '+arm+' accuracy',col(effects(arm)[j],'acc'))
                b.report(f'd{d} '+arm+' T',col(effects(arm)[j],'T'))
                b.report(f'd{d} '+arm+' demand',col(effects(arm)[j],'demand'))
            b.report(arm+' greater S (half ties)',avg(.5+.5*np.sign(col(effects(arm),'S'))))
        if arm not in 'H':
            b.report('H minus '+arm+' +/- S effect',avg(col(effects('H')-effects(arm),'S')))
    print('Secondary matched challenge vs broken orbits, low rows, plain, and late credit.')
    for ref in ('X','v','H'):
        for metric in ('S','acc','ce'):
            b.report('D+ minus '+ref+'+ '+metric,avg(get('D+',metric)-get(ref+'+',metric)))
            b.report('D minus '+ref+' signed '+metric,avg(col(effects('D')-effects(ref),metric)))
    print('Answer changes among all inputs. Arms followed by',*PAIRS)
    for arm in ACTIONS:
        raw(arm+' +/-',x[arm+'switch'].mean((0,1)))
        for s in '+-':
            raw(arm+s+' vs plain',x[arm+s+'base'].mean((0,1)))
    print('Dose check: worst relative edit length squared, squared step increment, fallback count,')
    print('max |cosine| to CE descent, to total T (only D/X/v), mean surviving direction fraction,')
    print('summed local R step length, added length, summed dot to credit, credit norm, projected norm.')
    for arm in ACTIONS:
        logs=np.stack([x[arm+s+'log'] for s in '+-']).reshape(-1,11)
        vals=np.r_[logs[:,:2].max(0),logs[:,2].sum(),logs[:,3:5].max(0),logs[:,5:].mean(0)]
        raw(arm,vals)
    print('Mechanism decomposition of mean strict success change; exact accounting, not path mediation.')
    print('Chosen T, remaining T, lower-order candidate offsets, support (four-way mean of all orders,')
    print('RMS normalized), then raw T and demand (two-way), normalized T and demand (two-way).')
    for arm in RELEASE+'v':
        vals=avg(x[arm+'swap'])
        raw(arm,vals.mean(0))
        for j,k in enumerate(PARTS):
            b.report(arm+' '+k,vals[:,j])
        selected=avg(x[arm+'rows'][:,:,0]-x[arm+'rows'][:,:,1])
        b.report(arm+' T selected rows',selected[:,0])
        b.report(arm+' T others',selected[:,1]-selected[:,0])
        raw(arm+' two panels S acc flip, +/-',avg(avg(x[arm+'panels'][:,:,0]-x[arm+'panels'][:,:,1])))
    print('Intervention checks during edit and after release. Steps 2304,3072,6144.')
    for arm in RELEASE:
        paths=avg(x[arm+'+path']-x[arm+'-path'])
        for j,t in enumerate((2304,3072,6144)):
            raw(arm+' +/- '+str(t),paths[:,j].mean(0))
            for metric in ('S','T','demand','acc'):
                b.report(arm+' +/- '+str(t)+' '+metric,col(paths[:,j],metric))
        for sign in '+-':
            vals=x[arm+sign+'path'][:,:,-1]-x['path'][:,:,-2]
            b.report(arm+sign+' released vs plain S',avg(col(vals,'S')))
    print('Individual forecasts of interventions. Joint exact match conditional on actual changes.')
    for arm in FORECAST+'r':
        alt=arm=='r'
        tgt='H' if alt else arm
        first='repeat' if alt else 'pred'+arm
        observed=effects(tgt)
        forecast=x[first+'+']-x[first+'-']
        tag='H repeat' if alt else arm+' field'
        for metric in ('S','T','demand','acc'):
            u,v=[col(rec,metric) for rec in (forecast,observed)]
            raw(tag+' '+metric+' means pred, actual, MAE', [u.mean(),v.mean(),abs(u-v).mean()])
            b.report(tag+' '+metric+' sign with half ties',avg(.5+.5*np.sign(u*v)))
            line(tag+' '+metric+' MSE gain vs zero',1-div(b.mean(avg((u-v)**2)),b.mean(avg(v**2))))
        pr=avg(x['Hreplay' if alt else arm+'predict'])
        raw(tag+' actual, predicted, both (answers then cubes)',pr.mean(0))
        for offset,label in ((0,'choice'),(3,'cube')):
            b.ratio(tag+' both when changed '+label,pr[:,offset+2],pr[:,offset])
            b.ratio(tag+' both when forecast change '+label,pr[:,offset+2],pr[:,offset+1])


def transfers(s,b):
    print('\nFirst',OTHER,'starts, fixed peak .01. Ordinary N uses signs of the two largest magnitudes only.')
    print('Width trajectories 2048, predicted 4096, actual 4096, 8192.',*NAMES)
    for task in 'PQN':
        for d in WIDTHS:
            q=key(d,task)
            p=s[q+'curve']
            for t,m in zip(('2048','pred','4096','8192'),p.mean(0)):
                raw(q+t,m)
            b.report(q+'S 4096',col(p[:,2],'S'))
            b.report(q+'S 8192',col(p[:,3],'S'))
            b.report(q+'accuracy 4096',col(p[:,2],'acc'))
            b.report(q+'S forecast MAE',abs(col(p[:,2]-p[:,1],'S')))
            hits=(col(p[:,2],'S')>0).sum()
            print(q+'positive estimated mass at 4096',hits,'of',len(p))
            if task=='P' and d!=16:
                rate=s[q+'rate']
                raw(q+'arc',avg(rate))
                b.report(q+'ARC peak minus .01 S',col(rate-p[:,2],'S'))
                b.report(q+'ARC peak minus .01 accuracy',col(rate-p[:,2],'acc'))
            if task=='Q':
                b.report(q+'Q minus P S at 4096',col(p[:,2]-s[key(d)+'curve'][:,2],'S'))
            if task!='P' and d in CORE:
                for mode in ('HLW' if task=='N' else 'HL'):
                    delta=s[q+mode+'+']-s[q+mode+'-']
                    raw(q+mode+' +/-',avg(delta))
                    for metric in ('S','acc','T','demand'):
                        b.report(q+mode+' +/- '+metric,col(delta,metric))
    for d,e in zip(WIDTHS,WIDTHS[1:]):
        for j,t in ((2,4096),(3,8192)):
            b.report(f'P d{e}-d{d} at {t} S',col(s[key(e)+'curve'][:,j]-s[key(d)+'curve'][:,j],'S'))
    def arm(t,m):
        return avg([s[key(d,t)+m+'+'][:OTHER]-s[key(d,t)+m+'-'][:OTHER] for d in CORE])
    for teacher in 'PQN':
        for metric in ('S','acc','T'):
            b.report(teacher+' pooled H difference '+metric,col(arm(teacher,'H'),metric))
            b.report(teacher+' H minus L effect '+metric,col(arm(teacher,'H')-arm(teacher,'L'),metric))
            if teacher=='N':
                b.report('N effect using P direction '+metric,col(arm(teacher,'W'),metric))
                b.report('N own minus P effect '+metric,col(arm(teacher,'H')-arm(teacher,'W'),metric))


def seeds(x):
    print('\nSeedwise strict fractions: id width fork flip predicted actual repeat acc H+ H- L+ L- D+ D- X+ X-')
    for i in range(N):
        for j,d in enumerate(CORE):
            raw(f'{SEED+i} {d}',[x[k][j,i,INDEX[m]] for k,m in
                [('fork','S'),('cut','flip'),('forecast','S'),('actual','S'),('repeat','S'),('actual','acc')]
                +[(arm+s,'S') for arm in 'HLDX' for s in '+-']])


def demo():
    # Exercise the full reporting shape on copies of the archive-key fixture.
    with np.load(CACHE/'fixture_score.npz') as f:
        s={k:np.repeat(v[None],N if k.startswith(('P8_','P12_')) and
                k[3 if k.startswith('P8') else 4:] not in ('curve','predict','rate') else OTHER,
                axis=0) for k,v in f.items()}
    for d in CORE:
        s[key(d)+"actual"][:,:3]=np.linspace(.01,.2,N)[:,None]+np.arange(3)*.1
    return s


def run(s):
    print('All score array bytes with sorted names',digest(s))
    print('Metric columns',*NAMES)
    print('S strict on all 8, pair strict vs partner, flip necessary last-axis pulse criterion for P,Q,')
    print('acc first-index argmax, partner and third errors, ties at maximum, strict per corner, CE,')
    print('T mean signed gap, abs mean absolute gap, q average sign, demand, surplus T-D,')
    print('scale centered logit RMS, purity T/abs, rms_miss negative part of T-D.')
    b=Boot(N,1791000)
    x={k[3:]:np.stack([s[key(d)+k[3:]] for d in CORE]) for k in s if k.startswith('P8_') and k!='P8_signals' and len(s[k])==N}
    summary(x,b)
    if '--primary' not in sys.argv:
        bottlenecks(x,b)
        interventions(x,b)
        transfers(s,Boot(OTHER,1791001))
        seeds(x)


if __name__=='__main__':
    if '--demo' in sys.argv:
        NP=128
        run(demo())
    else:
        run(load('scores'))


