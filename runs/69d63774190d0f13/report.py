"""Paired start resampling. Rows in panel files are independent initializations."""
import sys
from scipy.stats import spearmanr
from predict import FIELDS,PRED
from spec import *

def load(age,rep):
    with np.load(HERE/f'panel{age}_{rep}.npz') as data:
        return dict(data)

def intervals(terms,mask,key=START+7900):
    # Each term is (label, per-start contribution, comparator, population).
    names,rows,targets,pop=zip(*terms)
    rng=np.random.default_rng(key)
    weights=rng.multinomial(len(mask),np.ones(len(mask))/len(mask),size=20000).astype(float)
    keep=np.stack([mask if p=='high' else np.ones(len(mask),bool) for p in pop],1)
    vals=np.stack(rows,1)*keep
    theta=vals.sum(0)/keep.sum(0)
    sims=(weights@vals)/(weights@keep)
    sd=sims.std(0,ddof=1)
    valid=np.isfinite(sd)&(sd>1e-14)
    q=np.quantile(abs((sims[:,valid]-theta[valid])/sd[valid]).max(1),.95)
    bounds=np.c_[theta,theta-q*sd,theta+q*sd]
    print('simultaneous paired 95%% q=%.4f nterms=%d'%(q,len(names)))
    decisions=[]
    for k,(label,(v,l,h),target) in enumerate(zip(names,bounds,targets)):
        word='PASS' if l>target else 'OPP' if h<target else 'UNRES'
        if not valid[k]:word='DEGEN'
        print(f' {label:32} {v:12.6g} [{l:12.6g},{h:12.6g}] > {target:g} {word}')
        decisions.append(word)
    print('status',[(s,decisions.count(s)) for s in ('PASS','OPP','UNRES','DEGEN')])

def panel(z,p,age,rep,other=None):
    high=z['high']
    print('\nPANEL',age,rep,'high',high.sum(),'of',len(high))
    def arm(x): return list(z['arms']).index(x)
    def col(x): return list(z['metrics']).index(x)
    def V(x,m,t=-1):return z['val'][:,t,arm(x),col(m)]
    def S(x,t=-1):return z['s'][:,t,arm(x)]
    def Z(x,t=-1):return z[x][:,t,0]
    def onset(x):return Z(x,0)
    growth=S('N')-S('N',0)
    a0,a=onset('a'),Z('a')
    c,c0=Z('old')-Z('last'),onset('old')-onset('last')
    mid=.5*(a+a0)
    via9=(onset('last')-Z('last'))*mid
    old=(Z('old')-onset('old'))*mid
    inp=.5*(c+c0)*(a-a0)
    np.testing.assert_allclose(via9+old+inp,growth,atol=1e-9)
    pressure=S('N')-S('K')
    effect128=S('N',2)-S('K',2)
    mse=(p['pred'][:,0]-effect128)**2
    def stat(k):return p['stats'][:,FIELDS.index(k)]
    def H(x):return x[high].mean()
    he=H(growth)
    print('mean growth, via9, viaOld, viaInput, via9/gain, N-K, P-K',
          *[H(x) for x in (growth,via9,old,inp)],H(via9)/he,H(pressure),H(S('P')-S('K')))
    acc=V('K','hit')-V('N','hit')
    y=V('K','Y')-V('N','Y')
    diff=.5*np.log(V('N','L2')/V('K','L2'))
    terms=[('P1 native S growth',growth,5),('P1 via9 minus half gain',via9-.5*growth,0),
           ('P2 gH fraction near',stat('near'),.70),('P2 H L2 fraction far',stat('far_energy'),.80),
           ('P3 N-K minus half gain',pressure-.5*growth,0),
           ('P3 P-K minus half gain',S('P')-S('K')-.5*growth,0),
           ('P3 N-B minus .60(N-K)',S('N')-S('B')-.6*pressure,0),
           ('P3 .40(N-K) minus N-F',.4*pressure-S('N')+S('F'),0),
           ('P4 N-K log RMS(L)',diff,.02),
           ('P4 iid K-N lower',acc,-.005),('P4 iid N-K lower',-acc,-.005),
           ('P4 Y K-N lower',y,-.01),('P4 Y N-K lower',-y,-.01),
           ('P5 half zero MSE minus MSE',.5*effect128**2-mse,0)]
    intervals([(*t,'high') for t in terms],high)
    extra=[('Pm-G minus .5(N-K)',S('Pm')-S('G')-.5*pressure,0),('F-B',S('F')-S('B'),0),
           ('N-E',S('N')-S('E'),0),('N-W',S('N')-S('W'),0),('N-D',S('N')-S('D'),0),
           ('N-Q minus .5(N-K)',S('N')-S('Q')-.5*pressure,0)]
    if 'J' in z['arms']:
        extra.extend([('.5(N-K) minus N-J',.5*pressure-S('N')+S('J'),0),
                      ('.5(N-K) minus N-A',.5*pressure-S('N')+S('A'),0)])
    tests=[(*t,'high') for t in extra]
    if 'bad' in z:
        bad=(z['bad'][:,-1,:,col('ce')]>10).astype(float)
        tests.extend([('last feedback CE>10',bad[:,3],.05,'all'),
                      ('CE>10 last minus shifted',bad[:,3]-bad[:,4],0,'all'),
                      ('CE>10 last minus full',bad[:,3]-bad[:,1],0,'all')])
    intervals(tests,high)
    print('P5 N-K +128 mean, std, zero MSE',H(effect128),effect128[high].std(),H(effect128**2))
    for k,x in zip(PRED,p['pred'].T):
        print(f' {k:13} mean {H(x):9.4f} relative MSE {H((x-effect128)**2)/H(effect128**2):9.5f}',
              'rank',round(spearmanr(x[high],effect128[high]).statistic,4) if np.ptp(x[high]) else 'constant')
    if other is not None:
        d=other['s'][:,2,0]-other['s'][:,2,1]
        print('independent live sibling +128 MSE rel and rank',H((d-effect128)**2)/H(effect128**2),spearmanr(d[high],effect128[high]).statistic)
    print('frozen g diagnostic high means')
    print(' '.join(f'{k}={H(x):.6g}' for k,x in zip(FIELDS,p['stats'].T)))
    print('accumulation 8192 high: near won, near excluded, far, I, other, a_final, a_early, H count, near, H won, H tie, output tie')
    print('raw gradient/frequencies',z['means'][high,-1].mean(0)/8192)
    print('ties totals',np.rint(z['means'][:,-1,-2:].sum(0)*1024))
    print('rms batch grad',np.sqrt(z['sq'][high,-1,:7]/8192).mean(0))
    path=z['path'][:,-1]
    print('optimizer O9,a contributions plus two inherited terms',path[high].mean(0))
    errO=Z('last')-z['base'][:,-1,0]-path[:,:5].sum(1)-path[:,7]
    errA=Z('a')-z['base'][:,-1,1]-path[:,5:7].sum(1)-path[:,8]
    print('base drift O9,a',H(z['base'][:,-1,0]-onset('last')),H(z['base'][:,-1,1]-a0))
    print('residual O9,a mean and max incl float',H(errO),abs(errO).max(),H(errA),abs(errA).max())
    print('max matched errors and zero exceptions',z['err'].max((0,1,2)),z['zeros'][:,-1].sum())
    for mask,label in ((high,'HIGH'),(~high,'LOW')):
        print(label,'n',mask.sum(),'onset S,a,c,Qraw,raw CE,accuracy,Y,mean logRMS',*[np.mean(x[mask]) for x in
              (S('N',0),a0,c0,V('N','var',0),V('N','ce',0),V('N','hit',0),V('N','Y',0),.5*np.log(V('N','L2',0)))])
        print('arm S fixed | dS | peak | identity change n | a | c | logRMS | hit | CE | Hhit | Ihit | Y | D | pair | flip | wrong | peak CE | CE>10')
        for ar in z['arms']:
            ix=arm(ar)
            items=[S(ar),S(ar)-S('N'),z['peak'][:,-1,ix],z['a'][:,-1,ix],z['old'][:,-1,ix]-z['last'][:,-1,ix],
                   .5*np.log(V(ar,'L2'))]+[V(ar,k) for k in ('hit','ce','Hhit','Ihit','Y','D','pair','flip','wrong')]
            means=[f'{x[mask].mean():.6g}' for x in items]
            means.insert(3,str((z['index'][mask,-1,ix]!=z['j'][mask]).sum()))
            print(f'{ar:3}',*means,f"{V(ar,'ce')[mask].max():.6g}",(V(ar,'ce')[mask]>10).sum())
    for label,x in [('growth',growth),('via9',via9),('N-K',pressure),('logRMS N-K',diff),('iid K-N',acc),('Y K-N',y),('N-D',S('N')-S('D'))]:
        v=x[high]
        ids=z['ids'][high]
        print(label,'positive',sum(v>0),'of',len(v),'p0/10/50/90/100',np.quantile(v,[0,.1,.5,.9,1]),
              'min/max seeds',ids[v.argmin()],ids[v.argmax()],'drop abs top 5',v[np.argsort(abs(v))[:-5]].mean())
    if 'bad' in z:
        print('Selective feedback: CE>10 counts across 0,1,8,32,128,512 then +512 median/p95/max CE, worst id, CE on I and on non-H (overlap), hit, distance median/max')
        for k,armname in enumerate(z['b_arms']):
            val=z['bad'][:,:,k]
            ce=val[:,:,col('ce')]
            v=ce[:,-1]
            i=v.argmax()
            dist=z['b_dist'][:,-1,k]
            print(armname,(ce>10).sum(0),np.quantile(v,[.5,.95,1]),z['ids'][i],val[i,-1,col('Ice')],
                  val[i,-1,col('earlyCE')],val[:,-1,col('hit')].mean(),np.median(dist),dist.max())
        print('matched excess errors',z['b_err'].max(),'fallbacks',z['b_zeros'].sum())

if __name__=='__main__':
    age=int(sys.argv[1])
    rep=int(sys.argv[2])
    z=load(age,rep)
    p=z if not rep else load(age,0)
    other=load(age,1-rep) if (HERE/f'panel{age}_{1-rep}.npz').exists() else None
    panel(z,p,age,rep,other)
