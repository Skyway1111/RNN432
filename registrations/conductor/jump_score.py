from jump_eval import *
@cache
def indices(n):
    return np.vstack([np.arange(n),np.random.default_rng(871800).integers(n,size=(20000,n))])
@cache
def counts(n):
    return np.asarray([np.bincount(ix,minlength=n) for ix in indices(n)],float)/n
def avg(x):
    return counts(len(x))@x.reshape(len(x),-1).mean(1)
def median(x):
    return np.median(x[indices(len(x))],1)
def part(x,mask,med=False):
    if med:
        z=np.where(mask,x,np.nan)[indices(len(x))]
        return np.nanmedian(z,1)
    return avg(x*mask)/avg(mask)
def band(x):
    lo,hi=np.quantile(x[1:],[.025,.975])
    return f'{x[0]:.7g} [{lo:.7g},{hi:.7g}]'
checks=[]
def test(label,x,bound):
    a,b=bound if isinstance(bound,tuple) else (bound,float('inf'))
    c,d=np.quantile(x[1:],[.025,.975])
    ok=np.isfinite(x).all() and c>a and d<b
    checks.append((label,bound,band(x),'PASS' if ok else ('MISS' if np.isfinite(x).all() else 'INCONCLUSIVE')))
def loadall(g,z,tag,*fields):
    rows=[]
    for s in g:
        with np.load(target(s,z,tag)) as f:
            rows.append([f[k] for k in fields])
    return [np.stack(v) for v in zip(*rows)]
def local_score(g,z):
    d,n=z
    v,signs0=loadall(g,z,'prior','v','signs')
    loc,errs=loadall(g,z,'local','local','check')
    same=signs0[:,0]==signs0[:,1]
    pred=v[:,:,0].sum((1,2))
    C,_,total,J,S,U,one,many=loc.transpose(2,0,1)
    print('d',d,'n',n,'max integration difference',errs.max(),'prior',pred.mean(0))
    for j,u in enumerate(doses[:loc.shape[1]]):
        print('u',u,'data',loc[:,j].mean(0),'actual / forecast C J Euclidean',*[band(avg(a[:,j])/avg(pred[:,k]*u)) for a,k in [(C,0),(J,3),(U,4)]])
        print('rest cross fraction, multiple share',band(avg(total[:,j]-J[:,j]-S[:,j])/avg(total[:,j])),band(avg(many[:,j])/avg(J[:,j])))
    test(f'P1 d{d} C',avg(C[:,0])/avg(pred[:,0]),(.90,1.1))
    test(f'P1 d{d} J',avg(J[:,0])/avg(pred[:,3]),(.7,1.3))
    test(f'P1 d{d} J scaling',avg(J[:,2])/avg(J[:,0]),(.039,.090))
    test(f'P1 d{d} S scaling',avg(S[:,2])/avg(S[:,0]),(.0025,.006))
    def mae(y):return avg(abs(y-J[:,0]))
    val=mae(pred[:,3])
    print('J dynamic range',np.quantile(J[:,0],[0,.1,.5,.9,1]),'mean absolute residual',band(val),'mean',band(avg(J[:,0])))
    if d==16:test('P1 d16 rel MAE',val/avg(J[:,0]),(-np.inf,.30))
    for k in [0,1,2,4,5]:
        a=pred[:,k] if k<5 else np.roll(pred[:,3],1)
        error=mae(a*J[:,0].sum()/a.sum())
        print('vs calibrated',k,band(error),band(val/error))
        if d==16 and k in (0,2):test(f'P1 d16 vs col{k}',val/error,(-np.inf,.65))
    print('at 1/16 vs calibrated linear and quadratic from full',band(avg(abs(J[:,2]-J[:,0]/16))),band(avg(abs(J[:,2]-J[:,0]/256))))
    if d==2:
        print('same count',same.sum(),'opposite count',sum(~same))
        for r in [same,~same]:
            print('per sign',loc[r,0].mean(0),'median',np.median(loc[r,0],0))
        test('P1 d2 ratio',part(J[:,0],same)/part(J[:,0],~same),100.)
        test('P1 d2 median opposite',part(J[:,0]/S[:,0],~same,True),(-np.inf,.005))
def dynamic(g,z):
    d,n=z
    met,sig,alt,alt_sig,choice,overlap=loadall(g,z,'scores','main_met','main_sign','alt_met','alt_sign','choice','overlap')
    N,F,P,L,T,U,K,B,J,V,A,R=range(len(jobs))
    assert tuple(jobs)==tuple('NFPLTUKBJ VSR'.replace(' ',''))
    print('model',z,'exposures',len(g),'jobs',*jobs,'overlap LTUKSR',overlap.mean(0),'doses',doses)
    for m,h,k in ((met,sig,'main'),(alt,alt_sig,'replica')):
        print(k)
        for ix in (slice(1,16),slice(16,64)):
            r=m[:,:,ix].mean((0,2))
            f=h[:,:,ix].mean((0,2))
            for j,group in enumerate(r):
                print('t',ix,'u',doses[j*(2 if k=='replica' else 1)])
                for field,desc in [(0,'metric'),(1,'GGN')]:
                    sub=group[...,field]
                    print(desc,'forecast',sub[0,2],'effect',sub[:,0],'error',sub[:,1])
                print('R signs',f[j])
    E=met[:,:,16:,:,0,1].mean(2)
    Q=met[:,:,16:,:,1,1].mean(2)
    altE=alt[:,:,16:,:,0,1].mean(2)
    def rat(i,j,v=E,dose=2):return avg(v[:,dose,i])/avg(v[:,dose,j])
    print('main at 1/16 N/F',band(rat(N,F)),'replica',band(rat(N,F,altE,1)))
    print('main Q N/F',band(rat(N,F,Q)),'N vs forecast',band(avg(E[:,2,N])/avg(met[:,2,16:,N,2,1])))
    print('main median/quantiles N/F',np.quantile(E[:,2,N]/E[:,2,F],[0,.1,.5,.9,1]))
    if d==16:
        test('P2 d16 Q1',rat(N,F,Q,0),1.25)
        test('P2 d16 E1',rat(N,F,E,0),1.12)
        test('P2 d16 E1/16',rat(N,F),8.)
        test('P2 d16 Q1/16',rat(N,F,Q),12.)
        test('P2 d16 N scale',avg(E[:,0,N])/avg(E[:,2,N]),(-np.inf,40.))
        test('P2 d16 F scale',avg(E[:,0,F])/avg(E[:,2,F]),(155,360))
        for arm,lim in [(N,.40),(R,.55),(U,.80),(L,.75)]:
            test('P3 d16 T/'+jobs[arm],rat(T,arm),(-np.inf,lim))
        for arm in (K,A,P):
            print('T/',jobs[arm],band(rat(T,arm)))
        test('P3 d16 B/N',rat(B,N),(-np.inf,.35))
        test('P3 d16 J/N',rat(J,N),1.35)
        test('P3 d16 replica N/F',rat(N,F,altE,1),5.)
        test('P3 d16 replica N/B',rat(N,B,altE,1),1.5)
    elif d==4:test('P2 d4 N/F',rat(N,F),2.)
    else:
        signs=loadall(g,z,'prior','signs')[0]
        same=signs[:,0]==signs[:,1]
        ratio=E[:,2,N]/E[:,2,F]
        for r in (same,~same):print('d2 ratio',band(part(ratio,r,True)),np.quantile(ratio[r],[0,.1,.5,.9,1]) if r.any() else 'empty')
        test('P2 d2 N/F same over opposite',part(ratio,same,True)/part(ratio,~same,True),2.)
    # pooled both checkpoints & evaluation panels
    C=choice.mean((2,5))
    print('choice fractions across checkpoints, columns changed guessed hit hitwrong exact error changewrong fixed spoiled wrongwrong')
    for j,u in enumerate(doses):
        print('choice',u);print(C[:,j].mean(0))
    stats=C[:,2]
    def f1(i):return 2*avg(stats[:,i,2])/avg(stats[:,i,0]+stats[:,i,1])
    for i in (N,F,P,T,B,J):
        print('choice 1/16',jobs[i],band(avg(stats[:,i,0])),band(f1(i)),band(avg(stats[:,i,2])/avg(stats[:,i,0])),band(avg(stats[:,i,2])/avg(stats[:,i,1])))
    if d==16:
        test('P4 choice N/F',avg(stats[:,N,0])/avg(stats[:,F,0]),2.)
        test('P4 choice N/B',avg(stats[:,N,0])/avg(stats[:,B,0]),1.4)
        test('P4 F1 F-N',f1(F)-f1(N),.15)
def report(g,mode):
    np.set_printoptions(precision=7,linewidth=220)
    for z in sizes:
        if mode in ('all','local'):local_score(g,z)
        if mode in ('all','dynamic'):dynamic(g,z)
    print('Checks',len(checks),'pass',sum(c[-1]=='PASS' for c in checks))
    for entry in checks:print('registered',*entry)
if __name__=='__main__':
    report([865010] if 'check' in sys.argv else starts,sys.argv[1])
