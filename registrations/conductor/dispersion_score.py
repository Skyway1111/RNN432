from dispersion_bank import *
from functools import lru_cache

def stack(g,tag,*keys):
    table=[]
    for s in g:
        row=[]
        for t in ages0:
            with np.load(fn(s,t,tag)) as src:
                value=[src[k] for k in keys]
            row.append(value)
        table.append(tuple(map(np.stack,zip(*row))))
    return tuple(map(np.stack,zip(*table)))

class Score:
    def __init__(self,n):
        ix=np.random.default_rng(879957).integers(n,size=(20000,n))
        self.W=np.vstack([np.ones(n),[np.bincount(v,minlength=n) for v in ix]])/n
        self.passed=[]
    def mean(self,a):
        a=np.asarray(a)
        return self.W@a.reshape(len(a),-1).mean(1)
    def geo(self,a,b):
        def by_age(x):return self.W@x.reshape(len(x),len(ages0),-1).mean(2)
        return np.exp(np.log(by_age(a)/by_age(b)).mean(-1))
    def check(self,name,v,lo=-np.inf,hi=np.inf):
        limits=np.quantile(v[1:],[.025,.975])
        mark=''
        if lo!=-np.inf or hi!=np.inf:
            ok=lo<limits[0] and limits[1]<hi
            self.passed.append((name,bool(ok)))
            mark=f' ({lo:g},{hi:g}) '+('PASS' if ok else 'MISS')
        print(f'{name:42s} {v[0]:.6g} [{limits[0]:.6g},{limits[1]:.6g}]{mark}')
    def summary(self):
        good=sum(int(z) for _,z in self.passed)
        print('passed',good,'of',len(self.passed),'misses',[k for k,v in self.passed if not v])

def localscore(g,R):
    raw,sh,a,b=stack(g,'model','local','shapes','a','first')
    exact,iid=stack(g,'limits','exact','iid')
    read=exact.mean(2)
    signs=(a[:,:,None,0,:16]*b[:,:,:,0,:16]<0).sum(-1)
    print('opposite signs by age, X N P Q R and j,c,r ±',signs.sum(0))
    guess=raw[...,0,:].copy()
    guess[...,0]+=signs
    avg=R.mean
    for j,t in enumerate(ages0):
        print('age',t,'forecast C,J,JH then endpoint C,J,JH then iid, multiple jump shares')
        f=guess[:,j].mean(0);y=read[:,j].mean(0);v=iid[:,j].mean(0)
        for label,row in zip(ARMS0,np.hstack([f,y[:,:3],v,y[:,4:6]/y[:,1:3]])):
            print(label,*[f'{x:.7g}' for x in row])
        for k,label in enumerate('jcr'):
            i=5+2*k
            for col,tag in enumerate(['C','J','JH']):
                pred=avg(guess[:,j,i,col])/avg(guess[:,j,i+1,col])
                measured=avg(read[:,j,i,col])/avg(read[:,j,i+1,col])
                bnd=[[(.75,1.30),(2.,np.inf)],[(2.,np.inf),(.55,1.55)],[(-np.inf,.8),(2.,np.inf)]][k]
                q=bnd[col] if col<2 else (-np.inf,np.inf)
                R.check(f'P1 {t} {label} {tag}',measured,*q)
                R.check(f'   {t} {label} {tag} predicted/measured',pred/measured)
            for col,tag in enumerate(['W','m']):
                a0=sh[:,j,2*k:2*k+2,col]
                R.check(f'   {t} {label} {tag} length ratio',avg(a0[:,0])/avg(a0[:,1]))
        xa=read[:,j,5:,1];xb=guess[:,j,5:,1]
        print('individual J MAE/mean, conditional split, iid, sign accuracy')
        print(abs(xa-xb).mean()/xa.mean(),abs(exact[:,j,0,5:,1]-exact[:,j,1,5:,1]).mean()/xa.mean(),
              abs(iid[:,j,5:,1]-xa).mean()/xa.mean(),np.mean(xa[:,::2]>xa[:,1::2],0))
    c=guess[:,:,5:,0]
    j=guess[:,:,5:,1]
    y=read[:,:,5:,1]
    calibrate=lambda v:v*(y.sum((0,2))/v.sum((0,2)))[None,:,None]
    z=avg(abs(j-y))
    R.check('P1 J MAE/mean',z/avg(y),hi=.35)
    R.check('P1 J MAE vs calibrated C',z/avg(abs(calibrate(c)-y)),hi=.60)
    for k,name in enumerate(('W','m')):
        x=sh[:,:,:,k]
        for p in (1,2):
            R.check(f'J MAE vs calibrated {name}^{p}',z/avg(abs(calibrate(x**p)-y)))
    R.check('J MAE vs same pair mean',z/avg(abs((y+y[:,:,[1,0,3,2,5,4]])/2-y)))
    R.check('J MAE vs iid',z/avg(abs(iid[:,:,5:,1]-y)))

def causal(g,R):
    energy,free,once,err,length=stack(g,'actual','energy','switch','once','err','length')
    power,comp=stack(g,'model','metric','variants')
    mean=lambda x:x.mean(2)
    natural=mean(energy)
    switch=mean(free);single=mean(once)
    for k,label in enumerate('jcr'):
        p=2*k
        r=lambda a,i,j:R.geo(a[:,:,i,j],a[:,:,i+1,j])
        early=slice(1,4);rest=slice(16,64)
        x=r(natural,5+p,early);y=r(natural,12+p,early)
        for name,v,lo,hi in [('N/A',x,1.04,np.inf),('F/A',y,.90,1.1),('interaction',x/y,1.05,np.inf),
                         ('N-F',r(switch,p,early),1.45,np.inf),('O-F 2..16',r(single,p,slice(1,16)),1.75,np.inf),
                         ('late N-F',r(switch,p,rest),-np.inf,1.75)]:
            bounds=(lo,hi) if label!='c' else ((-np.inf,1.8) if name=='N-F' else (-np.inf,np.inf))
            R.check('P2 '+label+' '+name,v,*bounds)
        R.check('early predicted '+label,r(power[...,0],5+p,early))
        R.check('late predicted '+label,r(power[...,0],5+p,rest))
    print('each age, E in steps 2..4, 5..16, 17..64. Selected mean, observed, error, scaled length²')
    for u,t in enumerate(ages0):
        for b,e in [(1,4),(4,16),(16,64)]:
            print(t,b+1,e)
            parts=[power[:,u,:,:,0],natural[:,u],mean(err)[:,u],mean(length)[:,u]]
            out=np.stack([x[:,:,b:e].mean((0,-1)) for x in parts],1)
            for tag,row in zip(ARMSALL,out):print(tag,*[f'{q:.7g}' for q in row])
    def late(a):return a[...,16:].mean(-1)
    val=late(natural[:,:,1])
    y=late(power[:,:,1,:,0]);base=late(power[:,:,1,:,0]-power[:,:,1,:,1])
    direct=late(comp[:,:,1,0,:,0]);diag=late(comp[:,:,1,1,:,0])
    avg=R.mean
    R.check('P3 N predicted/observed',avg(y)/avg(val),.45,1.65)
    R.check('P3 N predicted/observed 4096',avg(y[:,1])/avg(val[:,1]),.60,1.50)
    R.check('P3 N observed/smooth',avg(val)/avg(base),8.)
    abserr=lambda x:avg(abs(x-val))
    R.check('P3 N MAE vs direct',abserr(y)/abserr(direct),hi=.80)
    R.check('P3 N MAE vs smooth',abserr(y)/abserr(base),hi=.75)
    R.check('N MAE vs diag',abserr(y)/abserr(diag))
    R.check('N MAE vs in-sample mean',abserr(y)/abserr(val.mean(0)))
    R.check('N MAE vs fitted smooth',abserr(y)/abserr(base*(val.mean(0)/base.mean(0))))
    R.check('N split MAE vs mean',avg(abs(late(energy[:,:,:2,1]).mean(2)-late(energy[:,:,2:,1]).mean(2)))/avg(val))
    for name,lo,hi in [('D',-np.inf,.62),('H',-np.inf,.70),('B',-np.inf,.30),('J',2.,np.inf)]:
        j=ARMSALL.index(name)
        effect=avg(late(natural[:,1,j]))/avg(val[:,1])
        pred=avg(late(power[:,1,j,:,0]))/avg(y[:,1])
        R.check('P3 '+name+'/N at 4096',effect,lo,hi)
        R.check('P3 '+name+'/N predicted/measured',pred/effect,.45,2.)
    for i,t in enumerate(ages0):
        print(t,'per-start predicted/observed, MAE/mean, fitted scale, calibrated MAE/mean, smooth, direct, diag MAE/mean, Pearson r, replicate r')
        for k,name in enumerate(('X','N','H','D','B','J')):
            index=ARMSALL.index(name)
            target=late(natural[:,i,index]);pred=late(power[:,i,index,:,0])
            smooth=pred-late(power[:,i,index,:,1])
            alt=late(comp[:,i,k,:,:,0])
            err1=lambda a:abs(a-target).mean()/target.mean()
            r0=late(energy[:,i,:,index])
            print(name,*np.round([pred.mean()/target.mean(),err1(pred),target.sum()/pred.sum(),err1(pred*target.sum()/pred.sum()),err1(smooth),err1(alt[:,0]),err1(alt[:,1]),np.corrcoef(pred,target)[0,1],np.corrcoef(r0[:,:2].mean(1),r0[:,2:].mean(1))[0,1]],4))

def odds(g,R):
    choices,count=stack(g,'actual','choice','count')
    local,pred,energy=stack(g,'model','local','choices','metric')
    i=np.array([4,8,16,32,64])-2
    hazard=local[:,:,2:5,:-1,0]*1024
    prob=-np.expm1(-hazard.cumsum(-1)[...,i])
    y=(count[:,:,:,2:5].cumsum(-1)[...,i]>0)
    xx=y.mean(2)
    avg=R.mean
    print('P,Q,R first switch by 4 8 16 32 64, actual then prediction')
    for k,t in enumerate(ages0):
        print(t,np.round(xx[:,k].mean(0),4),np.round(prob[:,k].mean(0),4))
    R.check('P4 Q +64 calibration',avg(prob[:,:,1,-1]-xx[:,:,1,-1]),-.1,.1)
    def bs(a):
        e=np.broadcast_to(a,xx.shape)
        return avg((y-e[:,:,None])**2)
    risk=bs(prob)
    R.check('P4 Brier advantage vs horizon',bs(xx.mean((0,1,2)))-risk,0.)
    R.check('Brier',risk)
    R.check('gain vs horizon and dose',bs(xx.mean((0,1)))-risk)
    R.check('gain vs all groups',bs(xx.mean(0))-risk)
    R.check('gain vs doubling linear extrapolation',bs(np.clip(hazard.cumsum(-1)[...,i],0,1))-risk)
    actual=choices[:,:,:,0].mean(2)/8192
    p=pred[:,:,:,0]
    print('disagreement measured and forecast by arm at 4,16,64, accuracy and net accuracy change; fractions')
    for k,t in enumerate(ages0):
        print(t)
        for j,key in enumerate(ARMSALL):
            a=actual[:,k,j];b=p[:,k,j]
            acc=choices[:,k,:,1,j].mean()/8192;gap=acc-choices[:,k,:,2,j].mean()/8192
            print(key,*[f'{q:.7g}' for q in [*a.mean(0),*b.mean(0),acc,gap]])
    for t,lo,hi in [(1,.5,1.7),(2,.4,1.8)]:
        obs=actual[:,:,1,t]
        full=p[:,:,1,t]
        smooth=pred[:,:,1,1,t]
        name=f'P4 N disagreement +{STEPS[t]+1}'
        R.check(name,avg(full)/avg(obs),lo,hi)
        err=lambda v:avg(abs(v-obs))
        R.check(name+' MAE vs smooth',err(full)/err(smooth),hi=1. if t==2 else np.inf)
        scale=np.sqrt(energy[:,:,1,STEPS[t],0])
        simple=scale*(obs.sum(0)/scale.sum(0))
        R.check(name+' MAE vs sqrt E',err(full)/err(simple))
        R.check(name+' MAE vs fitted constant',err(full)/err(obs.mean(0)))
    # direct event vs threshold count. Rank seed susceptibility without label fits.
    for j,arm in enumerate(('P','Q','R')):
        for h in range(5):
            a=xx[:,:,j,h]
            b=prob[:,:,j,h]
            print(arm,i[h]+2,'event, expected, paired Brier',a.mean(),b.mean(),((y[:,:,:,j,h]-b[:,:,None])**2).mean())

def report(g):
    r=Score(len(g));print('starts',len(g),'ages',ages0,'replicas',REPS)
    localscore(g,r);causal(g,r);odds(g,r);r.summary()
if __name__=='__main__':
    g=series if 'main' in sys.argv else range(865000,865000+int(sys.argv[1]))
    report(g)
