"""Pre-registered contrasts, simple rivals and continuous full-cohort checks."""
from study import *
from risk import MODELS,NAMES,path
from near import DIRECT,OPP,OPTIONS

ALG = list(MODELS).index('mechanistic')
GRID = [*TIMES[3:],65536]
ORDERS = ['NR','SR','BR','HG','ZA','LM','UR','VR']
OUT = 'Y fixed qlog V six acc pair HH Jauto HL'.split()


def means(q,group,keys,tag):
    print(tag,'n',len(group),'arm',*keys)
    for arm in q.arms:
        print(arm,*(f'{q(arm,k)[group].mean():.6f}' for k in keys))


def balance(d):
    z = d.pred['x']
    print('N, high/other, matched, distinct',d.n,len(d.high),len(d.other),len(d.match),len(np.unique(d.pred['pairs'])))
    print('Cut balance high, matched, all others, absolute standardized mean gaps vs matched, vs rest')
    for i,name in enumerate(NAMES):
        v = z[:,i]
        x,y,t = [v[g].mean() for g in [d.high,d.match,d.other]]
        print(name,*(f'{a:.6f}' for a in (x,y,t,abs(x-y)/v.std(),abs(x-t)/v.std())))
    print('Cut flags, scale, metrics')
    for k in ['A','Y','q','all','qlog','pol','six','pair','acc','D','Jauto','V']:
        x = d.base('N',k)
        print(k,*np.quantile(x,[0,.10,.5,.9,.99,1]).round(6))
    print('A8 >3, >10, all Q8 >3 >10',*((d.base('N',k)>t).sum() for k in ('A','all') for t in (3,10)))


def primary(d):
    q = d.current
    h,b = d.high,d.sub
    y = q('N','Y')
    print('P1 natural prognosis and pointwise intervals; units of log(1+A)')
    d.gap('high−rest Y',y,.30)
    pred = d.pred['yhat'][:,:,-2]
    mse = (y[:,None]-pred)**2
    err = mse[:,ALG]
    print('mean observed',y.mean(),'high',y[h].mean(),'matched',y[d.match].mean(),'MSE',err.mean())
    for k,name in enumerate(MODELS):
        if k==ALG:continue
        d.boot.mean('MSE '+name+' minus mechanistic',mse[:,k]-err,0. if k==0 else None)
    ix = [list(MODELS).index(a) for a in ['a','pol','acc','gain']]
    best = min(mse[:,ix].mean(0))
    print('P1 point best of single A pol acc gain vs mechanistic',best,err.mean(),'PASS' if best>err.mean() else 'MISS')
    b.mean('High minus matched Y',y[h]-y[d.match])
    print('P2 trained growth, high-risk stratum')
    s = {}
    for ab in ['NR','SR','UR','VR']:
        x = q.pair(ab,'Y')
        s[ab] = x
        b.mean(ab+' Y',x[h],.15 if ab=='NR' else .10)
    b.mean('NB fixed',q.pair('NB','fixed')[h],.20)
    print('P3 functional contribution from frozen source to frozen three')
    x = q.pair('SR','V')
    b.mean('SR V',x[h],.04)
    for key in ('Vnet','Vplus','nV','allV','otherV','Vauto','Vsham','exclV','Vconditional','oldMass'):
        b.mean('SR '+key,q.pair('SR',key)[h])
    s['V SR'] = x
    six = q.pair('SR','six')
    s['six SR'] = six
    b.mean('SR six',six[h])
    b.mean('SR six higher minus matched',six[h]-six[d.match])
    print('P3 secondary point strict high >.01 and matched lower',six[h].mean(),six[d.match].mean(),
          'PASS' if six[h].mean()>.01 and six[h].mean()>six[d.match].mean() else 'MISS')
    print('Secondary directional points high')
    for ab in ['ZA','HG','LM']:
        b.mean(ab+' high Y',q.pair(ab,'Y')[h])
        print('point >0','PASS' if q.pair(ab,'Y')[h].mean()>0 else 'MISS')
    print('Before fresh acquisition after dev intervention. All starts')
    for ab in ('CS','ZA'):
        d.boot.mean(ab+' Y',q.pair(ab,'Y'),.20)
    d.boot.mean('CS V',q.pair('CS','V'),0.)
    d.boot.mean('CS six',q.pair('CS','six'),.04,equiv=True)
    print('Sensitivity by 64-start RNG blocks, fixed membership')
    d.blocks('high',s,d.h.astype(float))
    d.blocks('all',{'CS Y':q.pair('CS','Y'),'ZA Y':q.pair('ZA','Y'),'V SR':x,'six SR':six})
    print('Held-out panel sensitivity high, common cases')
    for k in ('six','V','acc','pair','HL','LL','HH','otherV'):
        x = q.panels[k][h].mean(0)
        print('SR',k,x[:,ARMS.index('S')]-x[:,ARMS.index('R')])


def prognose(d,late):
    q = d.current
    a = q.slope('N','A')[:,3:]
    if late:
        a = np.column_stack((a,d.late('N','A')))
    strong = np.maximum.accumulate(a>10,axis=1)
    print('P1 event timing and regression: t, horizon count, first in grid, seen, seen from A8<3, transient, p, Brier, AUC; Y actual, forecast, MSE')
    for k,t in enumerate(GRID[:a.shape[1]]):
        active = a[:,k]>10
        seen = strong[:,k]
        p = d.pred['prob'][:,ALG,k]
        h = d.pred['yhat'][:,ALG,k]
        y = np.log1p(a[:,k])
        print(t,active.sum(),seen.sum()-(strong[:,k-1].sum() if k else 0),seen.sum(),
              (seen&(d.base('N','A')<3)).sum(),(seen&~active).sum(),*np.round([p.mean(),
              ((p-seen)**2).mean(),auc(p,seen),y.mean(),h.mean(),((y-h)**2).mean()],6))
    for k,t in [(5,32768)]+([(6,65536)] if late else []):
        seen = strong[:,k]
        y = np.log1p(a[:,k])
        print(t,'Predicted crossing: Brier AUC TP FP FN TN, Y MSE rho, Y top quintile actual mean')
        for j,name in enumerate(MODELS):
            p = d.pred['prob'][:,j,k]
            h = d.pred['yhat'][:,j,k]
            good = p>=.5
            print(name,*np.round([((p-seen)**2).mean(),auc(p,seen)],6),
                  (good&seen).sum(),(good&~seen).sum(),(~good&seen).sum(),(~good&~seen).sum(),
                  *np.round([((y-h)**2).mean(),rho(h,y) if h.std()>1.e-10 else np.nan,
                             y[np.argsort(-h)[:len(d.high)]].mean()],6))
        h = d.pred['yhat'][:,ALG,k]
        print('endpoint bins: n, forecast Y, actual Y, observed A>10, hit source, high residual score')
        for ids in np.array_split(np.argsort(h),10):
            print(len(ids),h[ids].mean().round(5),y[ids].mean().round(5),(a[ids,k]>10).sum(),
                  (q if k==5 else d.late)('N','same')[ids].mean().round(5),
                  (h[ids]-y[ids]).mean().round(5))
    if late:
        compare_late(d)


def compare_late(d):
    q,start = d.late,d.current
    p = start('N','A')>3
    hit = q('N','A')>10
    un = q('X','A')>10
    print('prior A32>3 predicts A64>10 TP FP FN TN',*(((hit==i)&(p==j)).sum() for i,j in [(1,1),(0,1),(1,0),(0,0)]))
    d.boot.fraction('sensitivity A32',p&hit,hit)
    d.boot.fraction('precision A32',p&hit,p)
    print('independent same start events both, only N, only X, neither',*(((hit==i)&(un==j)).sum() for i,j in [(1,1),(1,0),(0,1),(0,0)]))
    print('D<=0, |D|<.25',*((v('N','D')<=0).sum() for v in [start,q]),
          *((abs(v('N','D'))<.25).sum() for v in [start,q]))
    for tag,truth in [('JautoRel',q('N','JautoRel')),('Vauto',q('N','Vauto')),('Y',q('N','Y')),('six',q('N','six'))]:
        print('prospective 32768→65536',tag,'rho')
        for name in ('Y','fixed','qlog','Yall','pol','acc','JautoRel','Lrel','Vauto','six'):
            x = start('N',name)
            good = np.isfinite(x+truth)
            print(name,good.sum(),rho(x[good],truth[good]))
        for name,x in [('frozen cut risk',d.pred['yhat'][:,ALG,-1]),('gain',start('N','acc')-d.base('N','acc'))]:
            good = np.isfinite(x+truth)
            print(name,good.sum(),rho(x[good],truth[good]))
    for key in ('Y','qlog','V','Vauto','six','acc','HL'):
        d.boot.mean('abs suffix reset at 64 '+key,abs(q.pair('NX',key)))


def selected(d,q):
    loc = d.pred['sites']
    sens = d.pred['edge']
    ids = np.arange(16)
    # Compare rules on identical numbers of edges, even when no large gains arose.
    labels = ['selected','cut-Q','relative','raw','record gradient','net gradient','early Q','risk',
              'old readout','cut A selector','strongest Q sender','other sender','other receiver','best realized']
    out = []
    for ix,ev,w,x in zip(loc,sens,q.slot('N'),d.base.slot('N')):
        j,I = ix[0],ix[1:4]
        A = path(w)
        C = path(x)
        rank = lambda col:np.argsort(np.where(ids==j,-np.inf,ev[:,col]))[::-1][:3]
        from common import select
        a,i,_ = select(x)
        def best(Z):
            u = np.sum(np.sort(Z,axis=0)[-3:]**2,axis=0).argmax()
            return u,np.argsort(-Z[:,u])[:3]
        choices = [(j,I),*((j,rank(col)) for col in (0,1,7,2,4,8,5,6)),(a,i),best(C),
                   (ix[4],I),(j,ix[5:8]),best(A)]
        row = []
        for source,rows in choices:
            end,start = A[rows,source],C[rows,source]
            row.append((np.sum(end**2),np.sum(A**2),np.log1p(end).mean(),
                        (np.log1p(end)-np.log1p(start)).mean(),np.mean((start<.5)&(end>1)),
                        (np.linalg.norm(end)>1)))
        out.append(row)
    arr = np.array(out)
    print('Same-size site rules; dominated by outliers if only first mass statistic used')
    print('rule, sqrt pooled squared share, avg per-start fraction, mean log path, change log path, new <.5 to >1, >1 group norm')
    def per(row):
        v = row[:,0]/row[:,1].clip(min=1e-30)
        return [np.sqrt(row[:,0].sum()/row[:,1].sum()),v.mean(),*row[:,2:].mean(0)]
    for k,label in enumerate(labels):
        print(label,*np.round(per(arr[:,k]),6))
    for g,idx in [('high',d.high),('matched',d.match),('nonemerging',np.where(q('N','A')<=10)[0]),
                  ('strong descriptive',np.where(q('N','A')>10)[0]),('pre A<3',np.where(d.base('N','A')<3)[0])]:
        if len(idx):
            print(g,len(idx),'same-source, receiver hit',q('N','same')[idx].mean(),q('N','hit')[idx].mean(),
                  'selected',*np.round(per(arr[idx,0]),6))
    for k in (1,2,3,4,5,9,11,12):
        delta = arr[:,0,3]-arr[:,k,3]
        d.boot.mean('Growth gain vs '+labels[k],delta)


def direct(d):
    z = d.pred['immediate']
    q = d.current
    edges = q.data['values'].astype(float)
    opp = d.pred['opportunity']
    print('Selected three physiological forecasts from cut, full cohort')
    print('Opportunities',*OPP)
    for label,k in [('all',d.all),('high',d.high),('matched',d.match)]:
        print(label,*opp[k].mean((0,1)).round(7))
    print('Conditional Gaussian versus direct opportunity RMSE',
          np.sqrt(((opp[:,:,0]-opp[:,:,3])**2).mean()),'corr',rho(opp[:,:,0],opp[:,:,3]))
    print('Predicted effects −R_arm1 + R_arm2. Mean signed true, mean prediction, sign hit (ties .5),',
          'zero-relative MSE, correlations: raw, noise-adjusted and Adam update')
    for k,ab in enumerate(DIRECT):
        delta = edges[:,ARMS.index(ab[1])]-edges[:,ARMS.index(ab[0])]
        f = z[:,k]
        branch = f[:,0]
        for col,t in enumerate(TIMES):
            actual = delta[:,col]
            hit = .5+.5*np.sign(actual)*np.sign(branch)
            rmse = ((actual-branch)**2).mean()/max((actual**2).mean(),1e-30)
            print(ab,t,*np.round([actual.mean(),branch.mean(),hit.mean(),rmse,
                                  *[rho(v,actual) for v in (f[:,1],f[:,2],branch)]],7))
            if t==8193:
                e2 = (actual**2).mean(1)
                e = ((actual-branch)**2).mean(1)
                d.boot.fraction(ab+' +1 MSE / zero',e,e2)
                d.boot.mean(ab+' +1 MSE advantage vs batch MC',
                            ((actual-f[:,4])**2).mean(1)-e)
                d.boot.mean(ab+' +1 sign hit',hit.mean(1))
            if t in (8193,8256,12288,32768) and ab=='ZA':
                print('ZA timing, rho to actual per-edge amount')
                for c in (0,1,2,3,8,9,10,11,12,13,14):
                    print(OPP[c],round(float(rho(opp[:,:,c],actual)),6))
    print('Antagonism across CE terms, same weights')
    d.boot.mean('record pressure per-edge normalized',opp[:,:,11].mean(1))
    d.boot.mean('small minus large normalized',opp[:,:,10].mean(1))
    g = d.pred['edge']
    rows = d.pred['sites'][:,1:4]
    a = np.arange(len(rows))[:,None]
    r,total = g[a,rows,2],g[a,rows,4]
    d.boot.mean('nonrecord pressure per-edge normalized',(total-r).mean(1))
    print('proportion positive record, negative nonrecord, both',np.mean(r>0),np.mean(total<r),np.mean((r>0)&(total<r)))


def causal_forecasts(d):
    f = d.pred['delta']
    q = d.current
    print('Causal forecasts by pair and endpoint. Prediction versus observed; MSE relative to zero and archive mean, best single and weight and noPressure ratios to mean')
    for j,ab in enumerate(ORDERS):
        for i,k in enumerate(OUT):
            truth = q.pair(ab,k)
            pred = f[:,:,j,i]
            err = (truth[:,None]-pred)**2
            truth2 = (truth**2).mean()
            avg = err.mean(0)
            rat = avg/avg[0]
            print(ab,k,*np.round([pred[:,ALG].mean(),truth.mean(),pred[d.high,ALG].mean(),truth[d.high].mean(),
                                 avg[ALG]/truth2,rat[ALG],min(rat[1:10]),rat[-3],rat[-2],rho(pred[:,ALG],truth)],6))
            if ab in ('NR','SR','ZA') and k in ('Y','qlog','V','six'):
                for l in (0,-3,-2):
                    d.boot.mean(ab+' '+k+' MSE gain vs '+list(MODELS)[l],err[:,l]-err[:,ALG])


def contrasts(d,q,phase):
    main = 'A10 Y F10 fixed qlog Yall Yelse Yalt Ysender raw positive oldMass neg V Vauto nV otherV allV'.split()
    func = 'D G0 G1 absF erase lost found L J Jauto Jall six pair old6 LL LH HL HH HLold2 acc x9 x10 ce'.split()
    off = 'HLloss HHloss zSwitch zGain lowOn highOn baseOff fullOff old new iidHL iidHH iidLL maxRank tie tied'.split()
    print('Phase',phase,'full trained endpoints. Acute Z swap is last-step only, no retraining')
    for title,ids in [('all',d.all),('high',d.high),('matched',d.match),('other',d.other)]:
        for group in [main,func,off]:
            means(q,ids,group,title)
        print('Ratios of pooled means. D, nonpositive count, |D|<.25, L/D, J/D, auto J/D, erase/D, D/absF, erase/absF')
        for arm in q.arms:
            t = lambda k:q(arm,k)[ids]
            D = t('D')
            print(title,arm,D.mean().round(6),(D<=0).sum(),(abs(D)<.25).sum(),
                  *np.round([*(ratio(t(k).sum(),D.sum()) for k in ('L','J','Jauto','erase')),
                             *(ratio(t(k).sum(),t('absF').sum()) for k in ('D','erase'))],6))
    print('Matched paired causal effects, full cohorts')
    keys = 'Y fixed qlog Yall Yelse V Vauto otherV allV Vsham D G0 G1 erase six pair LL LH HL HH acc x9 x10'.split()
    for pair in (['NR','SR','CS','ZA','NB','VR','UR','DR','HG','LM','RW','NS'] if phase=='active' else
                 ['NR','SR','CS','ZA','NB','NS','NX']):
        d.boot.rows({pair+' '+name:q.pair(pair,name) for name in keys})
        if pair in ('SR','CS','ZA','NB','VR','HG','NX'):
            d.sub.rows({pair+' high '+name:q.pair(pair,name)[d.high] for name in keys})
    print('Paired iid choices, all / x9 record / x9 record then low. Changed, unique left correct, unique right correct, different wrong')
    for k,ab in enumerate(q.data['pairs']):
        x = q.data['swaps'][:,:,k].mean(1)
        for label,ids in [('all',d.all),('high',d.high),('match',d.match)]:
            print(phase,label,ab,*x[ids].mean(0).round(6))
    print('All eligible arms share input streams except X. Changes include correct and incorrect.')
    for pair in ('SR','ZA','CS'):
        for num,den in [('erase','absF'),('D','absF'),('J','D'),('L','D'),('Jauto','D'),('erase','D')]:
            h = d.high
            vals = d.sub.estimates(np.stack([q(a,k)[h] for a in pair for k in (num,den)],axis=-1))
            r = ratio(vals[:,0],vals[:,1])-ratio(vals[:,2],vals[:,3])
            describe(pair+' high '+num+'/'+den,r[0],r[1:])
    for label,filter_ in [('A8<3',d.base('N','A')<3),('A8<=.5',d.base('N','A')<=.5),
                          ('Q8<1',d.base('N','all')<1),('A8>3',d.base('N','A')>3),
                          ('lowest cut accuracy quintile',d.base('N','acc')<=np.quantile(d.base('N','acc'),.2))]:
        print('Pre-cut subset',phase,label,filter_.sum(),'and high',np.sum(filter_&d.h))
        for row in (filter_,filter_&d.h):
            if row.any():
                for ab in ['SR','NB','ZA','CS']:
                    print(ab,'mean change Y fixed V six acc and change strong rate, n',row.sum(),
                          *np.round([q.pair(ab,k)[row].mean() for k in ('Y','fixed','V','six','acc','A10')],6))
    for label,x in [('near all Q<1',d.base('N','all')<1),('high and A<3',d.h&(d.base('N','A')<3))]:
        for outcome in ('Y','fixed','V','six','acc'):
            d.boot.fraction('SR '+label+' '+outcome,x*q.pair('SR',outcome),x)


def motion(d):
    q = d.current
    log = q.data['log']
    print('Matched AdamW step statistics, sums over 24576 updates')
    print('arm path, raw path, removed, orig, changed sum squared gradients, opposite signs count, max abs/relative error, mean terminal difference')
    for i,a in enumerate(ARMS):
        r = log[:,i]
        print(a,*r[:,:6].mean(0).round(6),*r[:,6:].max(0),np.linalg.norm(q.slot(a)-q.slot('N'),axis=-1).mean())
    print('max cumulative length mismatch',np.max(abs(log[:,:-1,0]/log[:,0:1,0]-1)))
    for item in ('A','F','q','all','raw','elseQ'):
        print('Growth',item,*q.times)
        for a in ARMS:
            y = q.slope(a,item)
            if item!='raw': y = np.log1p(y)
            print(a,'all',*y.mean(0).round(6),'high',*y[d.high].mean(0).round(6))


def restoration(d):
    q = d.late
    print('After release at 32768',MORE)
    for item in ('A','F','q','all','raw','elseQ'):
        print('continuation',item)
        for a in q.arms:
            y = q.slope(a,item)
            if item!='raw': y = np.log1p(y)
            print(a,'all',*y.mean(0).round(6),'high',*y[d.high].mean(0).round(6))
    for pair in ('SR','NR','CS','ZA','NB'):
        for k in ('Y','fixed','qlog','V','otherV','allV','six','pair','acc'):
            b = d.current.pair(pair,k)
            a = q.pair(pair,k)
            d.boot.mean('release drift '+pair+' '+k,a-b)
            d.sub.mean('release high drift '+pair+' '+k,(a-b)[d.high])
    print('Acquisition vs baseline repeat variation from 8192 to 32768')
    for k in ('A','F','q','all','raw'):
        j = MOBILE.index(k)
        a = d.current.slope('N',k)[:,-1]
        b = q.data['again'][:,0,-1,j]
        if k!='raw': a,b = np.log1p(a),np.log1p(b)
        print(k,'paired abs diff, signed mean and rho',np.mean(abs(a-b)),np.mean(a-b),rho(a,b))


def analyse(d,late):
    print('All CIs pointwise paired starts conditional on panels. Draws',d.draws)
    balance(d)
    primary(d)
    prognose(d,late)
    motion(d)
    selected(d,d.current)
    direct(d)
    causal_forecasts(d)
    contrasts(d,d.current,'active')
    if late:
        selected(d,d.late)
        restoration(d)
        contrasts(d,d.late,'release')


if __name__=='__main__':
    late = 'active' not in sys.argv
    d = Study(release=late)
    analyse(d,late)
