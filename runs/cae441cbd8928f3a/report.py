"""Scores computed from the saved per-order clock arrays."""
import sys
import numpy as np

from common import B, H, K, L, ORDERS, ROOT, SPAN, Y, order_string
from design import FIRST, METHODS, digest
from acquire import SWAPS
from catalog import CASES, sets

SRC=ROOT/('tmp' if 'live' in sys.argv else 'evidence')


def data(stem):
    with np.load(SRC/(stem+'.npz')) as z:
        return {key:z[key] for key in z.files}


def interval(x,paired=False):
    x=np.asarray(x,dtype=float)
    if paired:
        x=x.reshape(-1,2).mean(1)
    if len(x)==0:
        return 'NA'
    rng=np.random.default_rng([5599000,len(x)])
    m=rng.choice(x,(8192,len(x)),replace=True).mean(1)
    lo,hi=np.quantile(m,[.025,.975])
    return f'{x.mean():.4f} [{lo:.4f},{hi:.4f}]'


def ranks(t, horizon=H):
    n=(t<=horizon).sum(1)
    fast=t.argmin(1)
    late=np.where(t<=horizon,t,-1).argmax(1)
    i=np.arange(len(t))
    return n,fast,late,np.where(n>0,t[i,late]-t[i,fast],0)


def coverage(t,h,label):
    n,fast,late,width=ranks(t,h)
    yes=n>0
    rows=np.arange(len(t))
    print(label,'total',t.size,'hits',n.sum(),'families none/mixed/all',sum(~yes),sum(yes & (n<t.shape[1])),
          sum(n==t.shape[1]),'spread>=128',sum(width>=128))
    print('  finite families',sum(yes),'mean first, last and spread',
          *[round(q[yes].mean(),4) for q in (t[rows,fast],t[rows,late],width)],
          'spread quantiles',np.quantile(width[yes],[0,.25,.5,.75,1]))
    return n,fast,late,width


def probe_rivals(t,qd,chosen):
    sorted_times=np.sort(t,axis=1).astype(float)
    n=t.shape[1]
    finite=np.sort(np.where(t<=H,t,0),axis=1)[:,::-1]
    for q in sorted(set(qd)):
        # Probability mass of the first chosen rank, q random distinct orders.
        mass=[q/n]
        for j in range(n-q):
            mass.append(mass[-1]*(n-j-q)/(n-j-1))
        mass=np.array(mass)
        assert abs(mass.sum()-1)<1e-12
        best=sorted_times[:,:len(mass)] @ mass
        worst=sorted_times[:,::-1][:,:len(mass)] @ mass
        sub=finite[:,:len(mass)]
        prob=(sub>0)@mass
        regret=(finite[:,0]@prob-(sub@mass).sum())/prob.sum()
        print('random distinct probes',q,'E min,max,spread',
              *[round(v.mean(),3) for v in (best,worst,worst-best)],
              'moment minus E spread',interval(chosen-(worst-best)),
              'late reach, conditional late regret',round(prob.mean(),4),round(regret,3))


def primary():
    p,d=data(f'proof{FIRST}_{H}'),data('design'+str(FIRST))
    r=p['counts'].astype(int)
    first,t,blocked,same,read=r.transpose(2,0,1)
    n,fast,late,width=coverage(t,H,'PRIMARY sustained')
    ok=n>0
    coverage(first,H,'single hit')
    i=np.arange(len(t))
    print('  unreachable seeds',FIRST+i[~ok],'unique success seeds',FIRST+i[n==1])
    print('  mixed rate',interval((n>0)&(n<len(ORDERS))),'spread>=128 rate',interval(width>=128))
    print('  single only',((first<=H)&(t>H)).sum(),'sustained then <Y at H',((t<=H)&(p['final']<Y)).sum())
    early=p['early']<=H
    print('  single-only cases with fewer than 32 ticks left including first hit',
          ((first<=H)&(first>H-SPAN+1)&(t>H)).sum())
    print('  hits by release',early.sum(),'new after',((~early)&(t<=H)).sum(),
          'misses at H', (t>H).sum())
    print('  final traps +/− all and no-hit',p['trap'].sum((0,1)),(p['trap']&(t>H)[...,None]).sum((0,1)))
    print('  T decomposition, last sign barrier b = 1+last t before T with same-sign input or no positive d')
    print('  among all successes immediate readiness T=b+31',(((t-blocked)==32)&(t<=H)).sum())
    b=blocked+1
    for label,q in [('T',t),('b',b),('T-b',t-b),('same count',same),('no read count',read)]:
        v=(q[i,late]-q[i,fast])[ok]
        print('  finite extreme delay',label,interval(v))
    picks=d['picks']
    print('  locked hash',digest(picks,d['pred']))
    actual=t[i[:,None,None],picks]
    delta=actual[:,:,1]-actual[:,:,0]
    print('twelve method in frozen code = six unique routes each duplicated. Measured work includes repetition.')
    print('Method | mean capped fast,slow | hits fast,slow | exact min successes | late hits,exact max | late regret on hits | slow-fast 95%')
    for j,name in enumerate(METHODS):
        f,s,l=actual[:,j].T
        late_hits=l<=H
        display='six x2' if name=='twelve' else name
        print(f'{display:12}',f'{f.mean():8.2f}',f'{s.mean():8.2f}',
              sum(f<=H),sum(s<=H),sum((f==t[i,fast])&ok),late_hits.sum(),
              sum((l==t[i,late])&ok), round((t[i,late]-l)[late_hits].mean(),3),interval(s-f,j==11))
    absent=d['pred'][:,0].min(1)>H
    print('no predicted finite success, reachable among those, late fallback successes',
          absent.sum(),sum(absent & ok),sum(absent & (actual[:,0,2]<=H)))
    print('forecast-fast conditional mean regret among hits',
          interval((actual[:,0,0]-t[i,fast])[actual[:,0,0]<=H]))
    print('actual fastest and latest successes | fast T within 32 | slow finite T within 128 | slow picks a real miss when possible')
    f,s,l=actual[:,0].T
    print(sum(ok),sum(ok & (f<=H)&(f-t[i,fast]<=32)),sum((l<=H)&(t[i,late]-l<=128)),
          sum((s>H)&(n<720)),sum(n<720))
    print('full transport slow-fast minus control, gap/CE oriented by observed aggregate sign')
    for j in [1,2,3,4,5,6,7,11]:
        sign=np.sign(delta[:,j].mean()) if j in (6,7) else 1
        print('  ',METHODS[j],interval(delta[:,0]-sign*delta[:,j],j==11))
    print('all-order forecast errors, MAE, abs>128, hit/nothit agreement, false hit, false miss')
    for j,q in enumerate(d['pred'].transpose(1,0,2)):
        err=abs(q-t)
        print('  ',METHODS[j],round(err.mean(),3),round((err>128).mean(),5),
              round(((q<=H)==(t<=H)).mean(),5),((q<=H)&(t>H)).sum(),((q>H)&(t<=H)).sum())
    print('suffix T swap restart at 1536 | mean fast,slow | transfer 95%')
    z=p['interventions'][:,:,:,1]
    shift=(z[:,:,0]-z[:,0,0,None]+z[:,0,1,None]-z[:,:,1])/2
    for j,name in enumerate(SWAPS):
        print(f'{name:6}',np.round(z[:,j].mean(0),3),interval(shift[:,j]))
    print('W minus mv transfer',interval(shift[:,1]-shift[:,2]))
    costs=p['costs']
    print('truth logical trajectories',t.size,'actual update calls',int(costs[:,0].sum()),
          'examples',int(costs[:,0].sum())*B, 'min signed slack',costs[:,4].min(),
          'max guard',costs[:,7].max(),'intervention min slack',costs[:,-1].min())
    print('mean CPU s, pool, tree, single training incl scoring',costs[:,3].mean(),costs[:,1].mean(),costs[:,2].mean())
    print('designer cost, coarse updates, evaluated training examples, mean inclusive CPU s, kernel CPU s')
    for j,(u,v) in enumerate(d['loads']):
        print('  ',METHODS[j],u,v,*np.round(d['clocks'][:,j].mean(0),7))
    print('  gap CE margin combined and greedy CPU',d['controls'].mean(0))
    clock=d['clocks'][:,0,0].mean()
    cost=costs[:,2].mean()
    q_cpu=int(clock/cost)
    q_ex=int(d['loads'][0,1]/(H*B))
    q_stop=int(d['loads'][0,1]/(np.minimum(H,t).mean()*B))
    print('random restart budgets CPU / full examples / stop-at-hit expected examples',q_cpu,q_ex,q_stop)
    execute=np.minimum(H,actual[:,0,:2]).sum(1).mean()
    q_pair=int((d['loads'][0,1]+B*execute)/(np.minimum(H,t).mean()*B))
    print('charge both chosen executions, expected additional updates',execute,'equivalent distinct probes',q_pair)
    probe_rivals(t,[1,2,q_cpu,q_ex,q_stop,q_pair],delta[:,0])
    print('capped random mean',t.mean(),'forecast lift fast / slow',
          interval(t.mean(1)-f),interval(s-t.mean(1)))
    for seed in (5591000,5591001,5591054,5591062,5591199):
        j=seed-FIRST
        print('witness',seed,'finite hits',n[j])
        cases=[]
        if n[j]:
            cases += [('earliest',fast[j]),('latest',late[j])]
        if n[j]<720:
            cases += [('miss',np.flatnonzero(t[j]>H)[0])]
        cases += list(zip(('forecast fast','forecast slow','forecast late'),picks[j,0]))
        for label,k in cases:
            print('  ',label,order_string(k),'first,T,b,same,noRead,accH',
                  first[j,k],t[j,k],b[j,k],same[j,k],read[j,k],round(p['final'][j,k],8))


def transfer():
    x=data('transfer5592000')
    print('TRANSFER digest',digest(x['picks']),'min slack',x['obs'][...,5].min())
    t=x['obs'][...,1]
    delta=t[:,:,1]-t[:,:,0]
    for j,label in enumerate(('conditional','iid')):
        print(label,'fast/slow/late mean',t[:,j].mean(0),'hits',(t[:,j]<=H).sum(0),
              'slow-fast',interval(delta[:,j]))
    print('interaction',interval(delta[:,0]-delta[:,1]),'mean setup,updates,CPU per triplet',x['costs'].mean((0,1)))


def extended():
    q=data(f'proof{FIRST}_16384')
    t=q['counts'][:,:,1]
    a=data(f'proof{FIRST}_{H}')['counts'][:len(t),:,1]
    np.testing.assert_array_equal(np.minimum(t,H+1),a)
    coverage(t,16384,'EXTENSION')
    print('  H4096 censored', (a>H).sum(),'rescued',((a>H)&(t<=16384)).sum(),
          'min slack',q['costs'][:,4].min())
    trapped=data(f'proof{FIRST}_{H}')['trap'][:len(t)].any(2)
    print('  no-hit sign certificate under restricted suffix',sum(trapped.ravel()),
          'of those eventually hit under iid',sum((trapped&(t<=16384)).ravel()))
    for seed in [5591000,5591054,5591062]:
        if not (SRC/f'full{seed}.npz').exists():
            continue
        w=data('full'+str(seed))
        z=w['times'][:,1]
        base=data(f'proof{FIRST}_{H}')['counts'][seed-FIRST,:,1]
        np.testing.assert_array_equal(np.minimum(z,H+1),base)
        if seed==FIRST:
            np.testing.assert_array_equal(np.minimum(z,16385),t[0])
        print('full schedule',seed,'hits at 4096,16384,2^20',*[sum(z<=j) for j in [H,16384,2**20]],
              'first-only',sum((w['times'][:,0]<=2**20)&(z>2**20)),'min slack',w['info'][:,3].min())
        if z.min()<=2**20:
            lo=z.argmin()
            hi=np.where(z<=2**20,z,-1).argmax()
            print('  earliest',order_string(lo),z[lo],'latest',order_string(hi),z[hi])


def cross():
    c=data('cross')
    print('POSTHOC fixed-pool swaps. Hit times up to 2^20, misses coded 1048577.')
    for name,z in zip(('1000 1000','1000 1062','1062 1000','1062 1062'),c['rows']):
        print('pool init suffix',name,'orders',*[order_string(j) for j in c['indices']],
              'T',z[:,1].astype(int))
    q=c['misses']
    print('  rerun 5591000 misses',len(q),'peak range',q[:,2].min(),q[:,2].max(),
          'sign barrier active at end',sum(q[:,9]==2**20))
    print('  min guard',min(z[...,5].min() for z in (q,c['rows'])))


def audits():
    r=data('rational')
    print('Fraction verification cases',len(r['errors']),'max absolute delta',r['errors'].max())
    for j,label in enumerate(('earliest','latest')):
        row=r['ties'][r['ties'][:,1]==j]
        print(label,len(row),'first qualifying step, positive ties',sum(row[:,4]>1e-12),
              'both strict support',sum((row[:,3]>0)&(row[:,5]>0)),
              'mirror hits',sum(row[:,7]>=Y),'strict accuracy hits',sum(row[:,8]>=Y),
              'mean tie',row[:,4].mean())


def catalog():
    for kind,(first,n,blocks) in CASES.items():
        plan=data(f'{kind}{first}-design')
        truth=data(f'{kind}{first}-truth')
        t=truth['times'].astype(int)
        print('CATALOG',kind,'set count,orders',t.shape,'success',sum((t<=H).ravel()),'/',t.size)
        print('  design hash',digest(plan['times']),'truth',digest(truth['times']))
        slack=truth['info'][:,3].copy()
        for j in np.flatnonzero(slack<=0):
            g=data(f'guard{first+j}')
            np.testing.assert_array_equal(g['times'],t[j].ravel())
            print('  guard fallback seed',first+j,'ambiguous',len(g['records']),'replay agrees, reduced slack',float(g['minimum']))
            for record in g['records'][:8]:
                print('    lexicographic index,step,raw,bound,Fraction',*record[:5])
            slack[j]=g['minimum']
        assert min(slack)>0
        print('  min certified slack',min(slack),'CPU/design,search',
              plan['info'][:,2].mean(),truth['info'][:,2].mean(),
              'updates/design,search',plan['info'][0,0],truth['info'][0,0])
        prob=(t<=H).mean(2)
        score=t.mean(2)
        optimal=score.argmin(1)
        adverse=score.argmax(1)
        expected=plan['times'].mean(2)
        rows=np.arange(n)
        def compare(label,s,paired=False):
            lo,hi=s.argmin(1),s.argmax(1)
            f,l=score[rows,lo],score[rows,hi]
            print(' ',label,'mean T fast,slow',round(f.mean(),4),round(l.mean(),4),
                  'contrast',interval(l-f,paired),'hit fractions',
                  round(prob[rows,lo].mean(),4),round(prob[rows,hi].mean(),4),
                  'exact mean-T sets fast,slow',sum(f==score.min(1)),sum(l==score.max(1)))
            return l-f
        compare('oracle',score)
        solver=compare('moment',expected)
        ce=compare('initial-CE',plan['controls'][:,1])
        compare('wrong-start',expected[rows^1],True)
        print('  solver minus oriented CE',interval(solver-np.sign(ce.mean())*ce))
        print('  maximum within-start range of set mean normalized gap',np.ptp(plan['controls'][:,0],axis=1).max())
        print('  pooled mean sorted-label gap cannot distinguish the matched sets' if kind=='matched'
              else '  unpaired subsets can change the gap distribution')
        print('  all 720 orders hit for best robust set in',sum(prob.max(1)==1),
              'starts, none hit for hardest robust set in',sum(prob.min(1)==0),
              'both properties in',sum((prob.max(1)==1)&(prob.min(1)==0)))
        print('  seed | fastest and latest successful course, T | best/worst set by uniform-order T, hit count, mean | minimax, maximin cap')
        members=sets(kind)
        def name(member):
            return ''.join(chr(65+int(j)) for j in member)
        def describe(row,idx):
            a,b=np.unravel_index(idx,row.shape)
            return name(members[a][ORDERS[b]])+' '+str(int(row[a,b])) if row[a,b]<=H else 'none'
        if kind=='matched':
            f=t[rows,optimal]
            l=t[rows,adverse]
            print('  matched-order best faster, tied, slower',sum((f<l).ravel()),sum((f==l).ravel()),sum((f>l).ravel()))
            for j in np.flatnonzero((f<=H).all(1)&(l<=H).all(1)):
                print('  all-hit sets',first+j,'fast order wins',sum(f[j]<l[j]),
                      'tie',sum(f[j]==l[j]),'delay quantiles',np.quantile(l[j]-f[j],[0,.25,.5,.75,1]))
        for j,row in enumerate(t):
            def summary(a):
                return name(members[a])+f' {sum(row[a]<=H)} {score[j,a]:.2f}'
            print(first+j,describe(row,row.argmin()),describe(row,np.where(row<=H,row,-1).argmax()),
                  summary(optimal[j]),summary(adverse[j]),row.max(1).min(),row.min(1).max())


def beta():
    b=data('beta5591300')
    print('OPTIMIZER TRANSFER digest',digest(b['picks']),'slack',b['obs'][...,5].min())
    assert b['obs'][...,5].min()>0
    times=b['obs'][...,1]
    delta=times[:,:,:,1]-times[:,:,:,0]
    for j,recipe in enumerate(('stock','short-v','short-v early','short-v late','zero m')):
        print(recipe,'paired slow-fast in full,short-v,no-m designs',*[interval(d) for d in delta[:,j].T])
    print('two-way interaction',interval(delta[:,0,0]-delta[:,0,1]+delta[:,1,1]-delta[:,1,0]))
    print('short-v design gains on short-v',interval(delta[:,1,1]-delta[:,1,0]))
    print('early excess loss',interval(delta[:,3,0]-delta[:,2,0]))
    print('zero m loss from stock',interval(delta[:,0,0]-delta[:,4,0]))


def median():
    from design import LATIN
    from dozen import DOZEN
    _median(5592200,LATIN)
    _median(5592400,DOZEN)
    plan=data('dozen5591500-True')
    truth=data('dozen5591500-False')
    print('M2,2 corrected orders digest',digest(plan['obs']),'slack',truth['obs'][...,5].min())
    print('  inclusive CPU, work and inner CPU mean forecast and actual',plan['clocks'].mean(0),truth['clocks'].mean(0))
    from common import select
    for label,idx in (('six',np.isin(DOZEN,LATIN)),('twelve',np.ones(12,dtype=bool))):
        p=np.array([select(row)[:2] for row in plan['obs'][:,idx]])
        t=truth['obs'][:,idx,1]
        f,s=t[np.arange(len(t))[:,None],p].T
        print(label,'mean fast,slow',f.mean(),s.mean(),'paired difference',interval(s-f))


def _median(first,ids):
    p=data(f'median{first}-plan')
    q=data(f'median{first}-truth')
    print('MEDIAN transfer accuracy digests',digest(p['acc']),digest(q['acc']))
    print('CPU train, integration (forecast then actual)',p['cpu'].sum(0),q['cpu'].sum(0))
    order=ORDERS[ids]
    print('panel',first,'unique orders',len(set(ids)),'slots',*[order_string(j) for j in ids])
    n=len(q['acc'])
    def rank(z):
        return np.column_stack([z.argmax(1),z.argmin(1)])
    rows=np.arange(n)
    weight=np.arange(6,0,-1)
    ce=rank(p['ce'][:,order] @ weight)
    midpoint=abs(-1+2*(np.arange(6)+.5)/6)
    geom=rank(np.tile(midpoint[order] @ weight,(n,1)))
    for y in (.65,.75):
        def completion(a):
            good=np.lib.stride_tricks.sliding_window_view(a>=y,3,axis=2).all(3)
            return np.where(good.any(2),128*(2+good.argmax(2)),6145)
        t=completion(q['acc'])
        pred=completion(p['acc'])
        picks=np.array([[np.lexsort((-a.max(1),z))[0],np.lexsort((a.max(1),-z))[0]]
                        for z,a in zip(pred,p['acc'])])
        print('Y',y,'min abs distance',abs(q['acc']-y).min(),'T mean actual / pred',t.mean(),pred.mean(),
              'MAE',abs(t-pred).mean(),'feasibility agreement',np.mean((t<=6144)==(pred<=6144)))
        print('  oracle successes',sum((t<=6144).ravel()),'/',t.size,'mixed starts',
              sum((t.min(1)<=6144)&(t.max(1)>6144)),'mean max-min',np.ptp(t,axis=1).mean())
        effects=[]
        for label,pair in (('moment',picks),('wrong',picks[rows^1]),('CE',ce),('geometry',geom)):
            f,s=t[rows[:,None],pair].T
            effects.append(s-f)
            print(' ',label,'fast,slow',f.mean(),s.mean(),'successful',sum(f<=6144),sum(s<=6144),
                  'effect',interval(s-f,label=='wrong'))
        print('  moment-minus-wrong',interval(effects[0]-effects[1],True))


def robust():
    q=data('robust')
    print('POSTHOC TIE AND TARGET ROBUSTNESS, fixed choices. Min slack, fallback count',
          q['margin'][:,0].min(),int(q['margin'][:,1].sum()))
    for key in ('forecast','matched'):
        print(key,'predicted fast/slow' if key=='forecast' else 'oracle sets by .90 uniform order (selected)')
        for h,y in enumerate((.90,.95)):
            for k,rule in enumerate(('first','second','strict')):
                f,s=q[key][...,h,k].transpose(1,0,2)
                print(y,rule,'hits fast,slow,total each',sum((f<=H).ravel()),sum((s<=H).ravel()),
                      f.size,'effect',interval((s-f).mean(1)))
                if key=='matched':
                    print('  5593006',sum(f[6]<=H),sum(s[6]<=H),'faster',sum(f[6]<s[6]),
                          'mean delay',(s[6]-f[6]).mean())


if __name__=='__main__':
    np.set_printoptions(precision=6,suppress=False)
    for key in sys.argv[1:]:
        if key!='live':
            globals()[key]()
