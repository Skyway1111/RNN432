"""All metrics in probability units unless a row is explicitly labelled CE."""
import sys
from common import *

def bootstrap(n,seed):
    return rng(seed).multinomial(n,np.full(n,1/n),size=20000).astype(float)/n

def band(x):
    lo,hi=np.quantile(x[1:],[.025,.975])
    return f'{x[0]:+.7f} [{lo:+.7f},{hi:+.7f}]'

class Stats:
    def __init__(self,n,seed=5499000):
        self.B=np.vstack((np.full(n,1/n),bootstrap(n,seed)))
    def mean(self,x): return band(self.B@x)
    def ratio(self,y,x): return band((self.B@y)/(self.B@x))
    def family(self,tests):
        x=np.stack([a for label,a in tests],axis=1)
        b=self.B@x
        mu=b[0]
        se=np.std(b[1:],axis=0,ddof=1)
        q=np.quantile(np.max(abs(b[1:]-mu)/np.maximum(se,1.e-15),axis=1),.95)
        print('All hypotheses oriented as positive slack above bound. Pointwise and simultaneous 95%.')
        print('critical value',round(q,5),'cleared',int(np.sum(mu-q*se>0)),'of',len(tests))
        for i,(lab,_) in enumerate(tests):
            lo,hi=mu[i]-q*se[i],mu[i]+q*se[i]
            print(f'{lab:32} {band(b[:,i])} [{lo:+.7f},{hi:+.7f}]',
                  'clear' if lo>0 else 'opposite' if hi<0 else 'open')

def diffs(d):
    return d['allscore'][:,:-1:2]-d['allscore'][:,1::2]

def future(d):
    return d['trajectory'][:,:,:-1:2]-d['trajectory'][:,:,1::2]

def ga(d,h):
    return future(d)[:,list(d['taps']).index(h),0,:2]*[1,-1]

def predictions(d):
    A=ga(d,0)
    x=diffs(d)
    B=x[:,1]
    sham=x[:,2,:2]*[1,-1]
    late=x[:,6]
    yoke=(d['yoke'][:,0,0,:2]-d['yoke'][:,0,1,:2])*[1,-1]
    tests=[
        ('P1 G > .001',A[:,0]-.001),
        ('P1 -A > .001',A[:,1]-.001),
        ('P1 joint > .60',(A>0).all(1)-.6),
        ('P1 G beats sham by .00075',A[:,0]-sham[:,0]-.00075),
        ('P1 -A beats sham by .00075',A[:,1]-sham[:,1]-.00075),
        ('P2 GB G > 0',B[:,0]),
        ('P2 GB -B > .0004',-B[:,2]-.0004),
        ('P2 GB G vs late > .0003',B[:,0]-late[:,0]-.0003),
        ('P2 late GB G < 0',-late[:,0])]
    for h,r in ((8,.5),(32,.25)):
        z=r*A-ga(d,h)
        tests.extend([(f'P3 +{h} G below {r} initial',z[:,0]),(f'P3 +{h} -A below {r} initial',z[:,1])])
    tests.extend([('P3 +8 yoke G above live',yoke[:,0]-ga(d,8)[:,0]),
                  ('P3 +8 yoke -A above live',yoke[:,1]-ga(d,8)[:,1]),
                  ('P4 dual G > 0',x[:,4,0]),('P4 dual A < 0',-x[:,4,1])])
    return tests

def regression(d,f):
    # Training split by learner. Each coordinate gets an independent response fit.
    n=len(d['ids'])//2
    s=Stats(n,5499060)
    x=ga(d,0)
    y=future(d)
    val=d['validation'][:,0]-d['validation'][:,1]
    rich=np.c_[np.ones(2*n),y[:,0,0,:3],val]
    p=f['pred'][:,0,:2]*[1,-1]
    print('Exploratory forecasts on last half only. First half used for OLS. Ratios of MSE to predicting zero.')
    for h in (8,32):
        a=ga(d,h)
        for k,what in enumerate(('G','-A')):
            target=a[:,k]
            def fit(z):
                return z@np.linalg.lstsq(z[:n],target[:n],rcond=None)[0]
            ans=(x[:,k],np.full(2*n,target[:n].mean()),fit(x[:,[k]]),fit(rich),fit(p[:,[k]]))
            print(h,what,'true mean',s.mean(target[n:]))
            for lab,b in zip(('copy','constant','scale','G A B valCE','prior scale'),ans):
                print(f'  {lab:12}',s.ratio((target[n:]-b[n:])**2,target[n:]**2))
    for j,k in ((0,0),(0,1),(1,0),(1,2)):
        a=y[:,0,j,k]
        p=f['pred'][:,j,k]
        print('initial forecast',d['names'][j],d['keys'][k],'MAE mean, sign fraction, MSE ratio zero',
              s.mean(abs(a[n:]-p[n:])),s.mean(a[n:]*p[n:]>0),s.ratio((a[n:]-p[n:])**2,a[n:]**2))

def report(name):
    d=load(HOME/f'live_{name}.npz')
    f=load(HOME/f'prior_{name}.npz')
    n=len(d['ids'])
    s=Stats(n)
    t,j,m,v=d['config']
    print('\nSTUDY',name,n,'starts',d['ids'][[0,-1]],'age',t,'stream offset',j,'prefixes',m,'validation',v)
    print('max residuals step, distance, CE slope, CE matched, dual calibration loss and slope',d['resid'].max(0))
    print('NumPy vs stock max grad, W, m, v',d['checks'].max(0))
    print('mean cosine with chosen direction after matching',d['align'].mean(0))
    print('untreated initial G A B',d['allscore'][:,-1,:3].mean(0))
    s.family(predictions(d))
    x=diffs(d)
    print('Before batch forecast and observed +0 hard outcomes. Joint = G up AND other target down.')
    for k,label in enumerate(d['names']):
        z=x[:,k]
        joint=(z[:,0]>0)&(z[:,2 if 'GB' in label else 1]<0)
        pf=None if k==4 else k-int(k>4)
        if pf is not None: print('prior',label,f['pred'][:,pf].mean(0))
        print(label,'G A B',*[s.mean(q) for q in z[:,:3].T], 'joint',joint.sum(),s.mean(joint))
        print('signs +G,-A,-B',*(z[:,0:3]*[1,-1,-1]>0).sum(0),'expected dot after adjustment',d['effective'][:,k].mean(0))
        print('paired CE train, calibration, validation',s.mean(d['ce'][:,k,0]-d['ce'][:,k,1]),
              s.mean(d['cal'][:,k,0]-d['cal'][:,k,1]),s.mean(d['validation'][:,2*k]-d['validation'][:,2*k+1]))
        print('switch changes',' '.join(d['pairs']),d['change'][:,k].mean(0))
        print('G low middle high, A low middle high',z[:,3:].mean(0))
    print('Difference in G and A versus T=1',s.mean(x[:,0,0]-x[:,3,0]),s.mean(x[:,0,1]-x[:,3,1]))
    print('Opposed +0 G A B signed difference of each arm versus native')
    for k in range(5):
        for sign in (0,1):
            z=d['allscore'][:,2*k+sign,:3]-d['allscore'][:,-1,:3]
            print(d['names'][k],'+-'[sign],*[s.mean(q) for q in z.T],
                  'CE',s.mean(d['validation'][:,2*k+sign]-d['validation'][:,-1]))
    y=future(d)
    np.testing.assert_array_equal(y[:,0],x[:,:int(d['live'])])
    print('Release through ordinary training. Last three columns are joint sign count, gross switch mass, both wrong.')
    for k,label in enumerate(d['names'][:int(d['live'])]):
        for l,h in enumerate(d['taps']):
            z=y[:,l,k]
            count=((z[:,0]>0)&(z[:,2 if k==1 else 1]<0)).sum()
            print(f'{label:5} {h:3}',*[s.mean(q) for q in z[:,:3].T],count,
                  *np.round(d['churn'][:,l,k,[0,6]].mean(0),7))
    print('GA mean retention ratios, sign counts G>0 & A<0 separately, fraction of initial jointly positive still joint')
    ini=ga(d,0)
    joint=(ini>0).all(1)
    for h in d['taps']:
        a=ga(d,h)
        print(h,*[s.ratio(ak,bk) for ak,bk in zip(a.T,ini.T)],*(a>0).sum(0),
              s.ratio(joint&(a>0).all(1),joint))
    print('GA yoke. Same native displacement yields G A, ratios, paired yoke minus live G A.')
    for l,h in enumerate(d['ytimes'][0]):
        a=(d['yoke'][:,l,0,:2]-d['yoke'][:,l,1,:2])
        L=ga(d,h)*[1,-1]
        print(h,*[s.mean(q) for q in a.T],*[s.ratio(q,p) for q,p in zip(a.T,(ini*[1,-1]).T)],*[s.mean(q) for q in (a-L).T])
    drift=d['weights'][:,:,0]-d['weights'][:,:,1]
    d0=drift[:,0]
    den=(d0*d0).sum(1)
    print('GA parameter difference projected onto initial direction, relative length, relative length outside R')
    for h,dh in zip(d['taps'],drift.transpose(1,0,2)):
        print(h,s.mean((dh*d0).sum(1)/den),s.mean(np.sqrt((dh*dh).sum(1)/den)),
              s.mean(np.sqrt(((dh[:,:16]**2).sum(1)+(dh[:,272:]**2).sum(1))/den)))
    regression(d,f)
    check=HOME/f'check_{name}.npz'
    if check.exists():
        z=load(check)
        print('Independent checks maxima')
        for k,u in z.items():
            if k!='mc': print(k,u.max(axis=0))
        print('Direct iid decisions n=32768 each. G A B paired independent signs.')
        for lab,a in zip(('GA','GB','dual','lateGB','GA+8','GA+32'),(z['mc'][:,::2]-z['mc'][:,1::2]).transpose(1,0,2)):
            print(lab,*[s.mean(u) for u in a.T])

if __name__=='__main__':
    np.set_printoptions(precision=8,linewidth=160)
    for study in sys.argv[1:]: report(study)
