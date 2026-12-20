"""Cross-fitted squares and within-base direction uncertainty on a frozen panel."""
from itertools import permutations
import sys
import numpy as np
from experiment import DRAWS, RAW, J, NETS, HERE, TMP, rng
from coupled import AXES, REPEATS
from controls import CAPS, POWER

N=6*J
B=20000
def fmt(a):
    return ' '.join(f'{v:.8g}' for v in np.ravel(a))
def square(a):
    return a[...,0]*a[...,1]
def cross(a,b):
    return .5*(a[...,0]*b[...,1]+a[...,1]*b[...,0])

def bootstrap():
    count=rng(5548000).multinomial(J,np.ones(J)/J,(B,6))
    freq=count.transpose(0,2,1).reshape(B,N)
    return np.vstack([np.ones(N),freq])/N

def measures(z):
    # Last dimension always indexes the independent half when present.
    q,m=z['q'],z['mass']
    n=np.arange(2,10)*np.arange(1,9)
    by_k=z['by_k']
    pband=(by_k.transpose(0,1,3,2)@n)/240
    gband=z['counts'].sum(3)/(240*7*DRAWS)
    pn=(pband*m).sum(-1)
    gn=(gband*m).sum(-1)
    p=pn@q.T
    g=(gn@q.T).transpose(0,2,1)
    y=z['raw']/RAW
    T=p[...,None]-y[:,None,:]
    D=p[...,None]-g
    O=g-y[:,None,:]
    total,d,o=square(T),square(D),square(O)
    mix=2*cross(D,O)
    np.testing.assert_allclose(total,d+o+mix,atol=1e-15)
    mask=(q!=0).astype(float)
    price=z['work'][:,:,:3].sum(-1)@mask.T+32768
    dense=price+(z['work'][:,:,3]+8192)@mask.T
    wall=z['wall']@mask.T
    var=y.mean(1)-square(y)
    iid=var[:,None]/np.floor(price/2880)
    return dict(p=p,g=g,y=y,truth=y.mean(1),T=T,D=D,O=O,total=total,d=d,o=o,mix=mix,
                work=price,dense=dense,wall=wall,var=var,iid=iid,pn=pn,gn=gn)

def primary(a,names):
    # Ratios use pooled numerators/denominators. Test margins avoid small noisy divisors.
    w=bootstrap()
    total,d,o,c,iid=[w@a[k][:N] for k in ('total','d','o','work','iid')]
    work_risk=total*c
    bs,r,t,rt,sparse,neg,pos,f,compact=[names.index(k) for k in ['base','R','T','RT','sparse','negative','positive','F','compact']]
    tests=[
        ('P1 O_base^2 / D_base^2 > 1',o[:,bs],d[:,bs],1,1),
        ('P1 O_RT^2 / O_base^2 < .55',o[:,rt],o[:,bs],.55,-1),
        ('P2 O_T^2 / O_R^2 < 1',o[:,t],o[:,r],1,-1),
        ('P2 O_T^2 / O_F^2 < 1',o[:,t],o[:,f],1,-1),
        ('P3 D_RT^2 / O_RT^2 > 1',d[:,rt],o[:,rt],1,1),
        ('P3 total_RT / total_base < .85',total[:,rt],total[:,bs],.85,-1),
        ('P3 total_RT / iid_RT > 10',total[:,rt],iid[:,rt],10,1),
        ('P4 work-risk sparse / RT < 1',work_risk[:,sparse],work_risk[:,rt],1,-1),
        ('P4 stretch work-risk compact / base < 1',work_risk[:,compact],work_risk[:,bs],1,-1)]
    val=np.stack([sg*(x-bound*y) for _,x,y,bound,sg in tests],1)
    se=val[1:].std(0,ddof=1)
    h=np.quantile(abs((val[1:]-val[0])/se).max(1),.95)
    print('Plan #2568 PRIMARY .004. Joint max standardized 95% margin bands, fixed bases, 20000 paired within-base direction resamples, multiplier',h)
    print('Ratios point, pointwise percentile 95%, denominator <=0 count. Then signed margin / original denominator, simultaneous lower and upper (positive supports).')
    for j,(name,x,y,bound,sg) in enumerate(tests):
        ok=y[1:]>0
        ratio=x[1:][ok]/y[1:][ok]
        margin=(val[0,j]+h*se[j]*np.array([0,-1,1]))/abs(y[0])
        verdict='supported' if margin[1]>0 else 'refuted' if margin[2]<0 else 'unresolved'
        print(name,fmt([x[0]/y[0],*np.quantile(ratio,[.025,.975])]),int((~ok).sum()),fmt(margin),verdict)
    print('Sensitivity with extra multiplies in vectorized execution and 8192 additional operations/node. Relative work-risk sparse / RT, compact / base',
          fmt([total[0,sparse]/total[0,rt]*a['dense'][:N,sparse].mean()/a['dense'][:N,rt].mean(),
               total[0,compact]/total[0,bs]*a['dense'][:N,compact].mean()/a['dense'][:N,bs].mean()]))
    print('Leave-one-base-out primary ratios, descriptive')
    for b in range(6):
        k=np.arange(N)%6!=b
        V,C,H,P,U=[a[key][:N][k].mean(0) for key in ('total','work','d','o','iid')]
        print(NETS[b],fmt([P[bs]/H[bs],P[rt]/P[bs],P[t]/P[r],P[t]/P[f],H[rt]/P[rt],V[rt]/V[bs],V[rt]/U[rt],V[sparse]*C[sparse]/(V[rt]*C[rt]),V[compact]*C[compact]/(V[bs]*C[bs])]))

def summary(a,names,z,sl):
    r={k:v[sl] for k,v in a.items()}
    D,O,T=r['D'],r['O'],r['T']
    cov=cross(D,O).mean(0)-cross(D.mean(0),O.mean(0))
    print('Half means raw RMS MC SE, grid base and rule 3 (RT primary, sparse lower) RMS MC SE',fmt([np.sqrt(np.mean(np.diff(r['y'],axis=1)**2)/4),
          *np.sqrt(np.mean(np.diff(r['g'],axis=2)**2,axis=(0,2))/4)[[0,3]]]))
    print('name, n, mean(T D O), MSE(total D O), 2E[DO], Cov(D,O), total/(D²+O²), IID MSE, total/iid, sparse and executed prices, batch wall s, work-risk/base, wall-risk/base')
    vals=[v.mean((0,2)) for v in [T,D,O]]
    total,d,o,mix,iid,price,dense,wall=[r[k].mean(0) for k in ('total','d','o','mix','iid','work','dense','wall')]
    info=np.stack([*vals,total,d,o,mix,cov,total/(d+o),iid,total/iid,price,dense,wall,total*price/(total[0]*price[0]),total*wall/(total[0]*wall[0])],1)
    for j,n in enumerate(names):
        print(n,np.count_nonzero(z['q'][j]),fmt(info[j]))
    print('Model heterogeneity. Each row: rule, base, mean signed total, projection, outer, total MSE, projection MSE, outer MSE, 2cross, total/iid')
    models=z['model'][sl,0]
    for n in ('base','R','T','RT','sparse','negative','positive','F','compact','opposite','degree5','degree7'):
        if n not in names: continue
        j=names.index(n)
        for b in range(6):
            h=models==b
            print(n,NETS[b],fmt([T[h,j].mean(),D[h,j].mean(),O[h,j].mean(),*[r[k][h,j].mean() for k in ('total','d','o','mix')],
                                 r['total'][h,j].mean()/r['iid'][h,j].mean()]))
    print('Conditional placement MSE and Bernoulli variance averaged at these nodes, conditional stratum MSE and variance. Positive rules only.')
    for n in ('base','R','T','RT','F','compact','opposite','degree5','degree7'):
        if n not in names: continue
        j=names.index(n)
        f=z['q'][j]
        print(n,fmt(np.r_[f@z['conditional'][sl].mean(0),*[np.sum(f[:,None]*z['mass']*z[k][sl].mean(0)) for k in ['cell','bern']]]))
    print('Refinement predicted vs physical. Mean forecast shift, mean true shift, true squared shift, discrepancy MSE, directional slope toward physical shift, wrong sign vs split grid/copy mean, wrong vs raw needed shift')
    for j,n in enumerate(names[1:],1):
        shift=r['p'][:,j]-r['p'][:,0]
        delta=r['g'][:,j]-r['g'][:,0]
        print(n,fmt([shift.mean(),delta.mean(),square(delta).mean(),square(delta-shift[:,None]).mean(),
                     (shift@delta.mean(1))/(shift@shift),np.sum(shift*delta.mean(1)<0),np.sum(shift*T[:,0].mean(1)>0)]))
    if 'RT' in names:
        i=names.index('RT')
        j=names.index('sparse')
        print('RT minus sparse mixed difference: forecast RMS, physical MS, projection-residual MS')
        print(fmt([np.sqrt(np.mean((r['p'][:,i]-r['p'][:,j])**2)),square(r['g'][:,i]-r['g'][:,j]).mean(),square(D[:,i]-D[:,j]).mean()]))
    print('Independent randomized controls. Cap, MAC, stops, wall s, total MSE, total/iid at cap, total/base, total/rule3')
    for j,cap in enumerate([*CAPS,2880*2**POWER]):
        data=z['cheap'][sl,j]
        mse=square(data[:,0,None]-r['y']).mean()
        print(cap,fmt([data[:,1].mean(),np.sum(data[:,2]!=data[:,3]),data[:,4].mean(),mse,
                       mse/(r['var'].mean()/np.floor(cap/2880)),mse/total[0],mse/total[3]]))

def continuous(a,z,sl):
    p,y0,y1,cost=np.moveaxis(z['continuous'][sl],-1,0)
    n=p.shape[1]
    e=p-.5*(y0+y1)
    ideal=(e.sum(1)**2-(e*e).sum(1))/(n*(n-1))
    cond=((p-y0)*(p-y1)).mean(1)
    var=(.5*(y0+y1)-y0*y1)
    conditional_iid=(var/np.floor(cost/2880)).mean(1)
    avg=cost.mean(1)
    bias=e.mean(1)
    print('Continuous outer, true iid contexts per copy',n)
    print('base j: signed ideal D, D² from distinct contexts, conditional MSE, matched conditional iid MSE, MAC/context')
    for model,row in zip(z['model'][sl],np.stack([bias,ideal,cond,conditional_iid,avg],1)):
        b,j,_=model
        print(NETS[b],j,fmt(row))
    print('Continuous aggregate signed bias, ideal D², conditional MSE, conditional MSE/iid, equivalent iid MAC, ideal D² / iid error at 240 average unshared context prices',
          fmt([bias.mean(),ideal.mean(),cond.mean(),cond.mean()/conditional_iid.mean(),2880*a['var'][sl].mean()/ideal.mean(),
               ideal.mean()/(a['var'][sl]/np.floor(240*avg/2880)).mean()]))
    print('Relative to continuous projection. Rule, D_grid², E[Dgrid*Dcontinuous], E[(Dgrid-Dcont)²], E[(Pgrid-Pcontinuous)²], 2 E[Dcontinuous*(Pgrid-Pcontinuous)]')
    for j,nm in enumerate(z['names']):
        d=a['d'][sl,j].mean()
        dd=np.mean(a['D'][sl,j].mean(1)*bias)
        diff=d+ideal.mean()-2*dd
        t=a['total'][sl,j].mean()
        tt=np.mean(a['T'][sl,j].mean(1)*bias)
        print(nm,fmt([d,dd,diff,t+ideal.mean()-2*tt,2*(tt-ideal.mean())]))

def factorial(a,z):
    # Cost function is squared quadrature error using only the listed discrete axes.
    v=z['factorial'].transpose(0,2,3,1)
    d=v-v[:,0:1]
    e=d.sum(2)
    print('Paired discrete vs continuous substitution on actual inputs, independent of grid/direct estimates.',REPEATS,'draws/role/slot/half.')
    print('Axis name denotes DISCRETE original grid coordinates. Others continuous. Mean O, negative fourth and positive fourth pieces, MS, MSneg, MSpos, 2cross')
    for k,name in enumerate(AXES):
        side=d[:,k]
        print(name,fmt([e[:,k].mean(),*side.mean((0,2)),square(e[:,k]).mean(),*square(side).mean(0),2*cross(side[:,0],side[:,1]).mean()]))
    # Independent products also allow comparing a Shapley attribution of squared risk to
    # covariance with base error, avoiding the shared-reference noise of raw correlations.
    sq=square(e)
    full=a['O'][:N,0]
    print('Base O² estimates: main, independent factorial, and product between designs',fmt([square(full).mean(),sq[:,-1].mean(),np.mean(full.mean(1)*e[:,-1].mean(1))]))
    print('Base O discrepancy MS corrected',fmt([square(full-e[:,-1]).mean()]))
    parts=np.zeros((N,3,2))
    risk=np.zeros((N,3))
    for perm in permutations(range(3)):
        mask=0
        for j in perm:
            nxt=mask+(1<<j)
            parts[:,j]+=(e[:,nxt]-e[:,mask])/6
            risk[:,j]+=(sq[:,nxt]-sq[:,mask])/6
            mask=nxt
    np.testing.assert_allclose(parts.sum(1),e[:,-1],atol=1e-14)
    np.testing.assert_allclose(risk.sum(1),sq[:,-1],atol=1e-14)
    w=bootstrap()
    cov=parts.mean(2)*full.mean(1)[:,None]
    print('Axis Shapley effect signed, Shapley squared-risk change, Shapley risk fraction, covariance allocation share using independent main O, pointwise 95% for Shapley change')
    for j,label in enumerate(['F','R','T']):
        delta=w@risk[:,j]
        print(label,fmt([parts[:,j].mean(),delta[0],delta[0]/sq[:,-1].mean(),cov[:,j].mean()/cov.sum(1).mean(),*np.quantile(delta[1:],[.025,.975])]))
    print('Axis effect on O² replacing just one DISCRETE axis by continuous (positive = beneficial). Also against independent main O, and R+T combined')
    for m,tag in [(1,'F'),(2,'R'),(4,'T'),(6,'RT')]:
        gain=w@(sq[:,7]-sq[:,7-m])
        shift=e[:,7]-e[:,7-m]
        print(tag,fmt([gain[0],*np.quantile(gain[1:],[.025,.975]),np.mean(shift.mean(1)*full.mean(1)),square(shift).mean()]))
    print('Factorial raw estimates: accuracy 8 discrete subsets per half and copy, bit order F R T')
    for i,row in enumerate(v):
        print(i,fmt(1+row.sum(1).T))

def sign_test(a,z):
    ids=z['sign_ids']
    mass=z['mass'][ids]
    post=np.sum(z['sign_preds']*mass,axis=-1)
    delta=(post-a['pn'][:N,ids])@z['q'][0,ids]
    d=a['D'][:N,0]
    t=a['T'][:N,0]
    print('Exploratory sign knot on trained models: mean shift, RMS shift, old and new D², old and new total, price ratio, shifts by copy')
    price=a['work'][:N,0]+(z['sign_costs'][:,:,:3]-z['work'][:N,ids,:3]).sum((1,2))
    print(fmt([delta.mean(),np.sqrt(delta@delta/N),square(d).mean(),square(d+delta[:,None]).mean(),
               square(t).mean(),square(t+delta[:,None]).mean(),price.mean()/a['work'][:N,0].mean(),*delta]))

def detail(a,z):
    print('Projected bias by negative F, positive F, three label bands, and 8 positions. Each group sums to signed model D.')
    n=np.arange(2,10)*np.arange(1,9)
    # Reference counts converted to contributions with their actual group probability.
    dif=z['by_k'][:N]*n[None,None,:,None]/240-z['counts'][:N].mean(1)/(240*7*DRAWS)
    for j,name in enumerate(z['names']):
        if name not in ['base','R','T','RT','F','compact','sparse','opposite']: continue
        h=dif.mean(0)*z['q'][j,:,None,None]*z['mass'][:,None,:]
        print(name,fmt([h[z['x'][:,0]<.5].sum(),h[z['x'][:,0]>.5].sum(),*h.sum((0,1)),*h.sum((0,2))]))
        np.testing.assert_allclose(h.sum(),a['D'][:N,j].mean(),atol=2e-14)
    print('Per-copy signed errors, outer, propagation, 2cross and matched-iid ratios. Errors are point estimates vs mean reference, products are corrected. Negative squared estimates retained.')
    for i,(b,j,s) in enumerate(z['model']):
        print('copy',i,NETS[b],j,(.002,.004)[s],'raw halves',*z['raw'][i])
        for k,name in enumerate(z['names']):
            print(name,fmt([a['p'][i,k],*a['g'][i,k],a['T'][i,k].mean(),a['O'][i,k].mean(),a['D'][i,k].mean(),a['mix'][i,k],a['total'][i,k]/a['iid'][i,k]]))

def report(path):
    with np.load(path) as f:
        z=dict(f)
    a=measures(z)
    names=list(z['names'])
    primary(a,names)
    print('Primary .004, all six public bases × three directions')
    summary(a,names,z,slice(None,N))
    continuous(a,z,slice(None,N))
    factorial(a,z)
    sign_test(a,z)
    detail(a,z)
    with np.load(path.with_name('lower.npz')) as f:
        lo=dict(f)
    la=measures(lo)
    print('Descriptive .002 paired first direction per base, 280-node union. Rule 3 = sparse.')
    summary(la,list(lo['names']),lo,slice(None))
    continuous(la,lo,slice(None))
    detail(la,lo)

if __name__=='__main__':
    report((TMP if len(sys.argv)>1 and sys.argv[1]=='fresh' else HERE)/'measurements.npz')
