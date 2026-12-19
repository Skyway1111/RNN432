"""Transfer from parent data. No fitting on any new start."""
import sys
import numpy as np
from scipy.special import ndtr
from model import HERE,RNG,parts,rows
from trial import digest

FEATURES='orientation veto |a| outputProduct rowStrength colStrength otherInputs otherOutputs self Tbias Terr Q pulse pressure integrated direct'.split()


def predicted(s,j,x):
    w,m,v=s.astype(float)
    a,r,o=parts(w)
    z=x[:,:9]
    h=np.zeros((len(z),16))
    u=a.clip(0)
    gamma=[]
    for t in z.T:
        h=(h@r.T+t[:,None]*a).clip(0)
        gamma.append(-r[j]@u/a[j])
        u=(r@u).clip(0)
    idx=z.argsort(axis=1,kind='stable')[:,[-1,-2]]
    M,S=np.take_along_axis(z,idx,axis=1).T
    Q=ndtr(-S)
    p=ndtr(-M)/Q
    T=-h@r[j]/a[j]
    mass=ndtr(-T)
    g=np.minimum(p*(Q-mass).clip(0),(1-p)*mass)*(o[idx[:,0],j]-o[9,j])*np.sign(a[j])
    expected=h.T@g/len(x)
    sensitivity=h.T@np.exp(-.5*T**2)/(len(x)*np.sqrt(2*np.pi))
    pressure=sensitivity@(expected/(np.sqrt(v[rows(j)])+1e-8))/a[j]
    veto=o[:-1,j].mean()-o[9,j]
    b=np.arange(16)!=j
    norm=np.linalg.norm
    return np.array([float(a[j]<0),veto,abs(a[j]),abs(a[j])*veto,norm(r[j,b]),norm(r[b,j]),
                     norm(a[b]),norm((o-o.mean(0))[:,b]),-r[j,j],(T-M).mean(),
                     np.mean((T-M)**2)**.5,np.mean(ndtr(T)-ndtr(M)),np.std(gamma),
                     pressure,norm(expected),sensitivity@expected/a[j]])


def old():
    d=np.load(HERE/'.cache/old.npz')
    final=np.load(HERE/'.cache/oldscore.npz')['main'][:,:,1]
    now=np.load(HERE/'.cache/oldsnap.npz')['z'][:,3,:,4]
    x=np.stack([predicted(s,j,RNG(2440800+i).normal(size=(2048,10)))
                for i,(s,j) in enumerate(zip(d['s'],d['j']))])
    y=np.stack([now[:,1]-now[:,0],final[:,1]-final[:,0]],axis=-1)
    np.savez(HERE/'parent.npz',x=x,y=y)
    return x,y


def forecast(x,y,q):
    # Fixed ridge on standardized features. Each prediction is a linear function of prior outcomes.
    q=np.atleast_2d(q)
    sign=x[:,0,None]==q[:,0]
    class_mean=(sign.T@y)/sign.sum(0)[:,None]
    def fit(cols):
        loc=np.mean(x[:,cols],axis=0)
        scale=np.std(x[:,cols],axis=0)
        train=(x[:,cols]-loc)/scale
        test=(q[:,cols]-loc)/scale
        ridge=train.T@train+np.eye(len(cols))*len(x)*.25
        return y.mean(0)+test@np.linalg.solve(ridge,train.T@(y-y.mean(0)))
    return np.stack([np.broadcast_to(y.mean(0),class_mean.shape),class_mean,fit(range(13)),
                     fit([0,13]),fit(range(16)),fit([0,12]),fit([0,5]),fit([0,4,5,8,12])],axis=1)


def development():
    x,y=old()
    print('Development only. Feature vs r0 and r2048 U−N')
    for k,z in zip(FEATURES,x.T):
        print(k,np.mean(z).round(5),np.corrcoef(np.column_stack([z,y]).T)[0,1:].round(3))
    out=[]
    for i in range(len(x)):
        use=np.arange(len(x))!=i
        out.append(forecast(x[use],y[use],x[i])[0])
    out=np.array(out)
    print('LOO MSE relative to intercept')
    err=np.mean((out-y[:,None,:])**2,axis=0)
    print(err/err[:1])
    print('Pearson',np.stack([[np.corrcoef(out[:,k,r],y[:,r])[0,1] for r in (0,1)] for k in range(out.shape[1])]))
    print('parent',digest(dict(x=x,y=y)))


def validate(b,c,first=40):
    prior=np.load(HERE/'parent.npz')
    print('Parent features and responses',digest(dict(prior)))
    xs=np.stack([predicted(s,j,RNG([2450000+i,c.age]).normal(size=(2048,10)))
                 for i,(s,j) in enumerate(zip(c.pre[:,0],c.j)) if i>=first])
    yhat=forecast(prior['x'],prior['y'],xs)
    y=np.stack([c.diff(r=r)[first:] for r in (0,2048)],axis=1)
    print('Individual contrasts in indices',first,'through',len(c.j)-1,'prediction digest',digest(dict(x=xs,y=yhat)))
    def correlation(x,t):
        cov=b.mean(x*t)-b.mean(x)*b.mean(t)
        return cov/np.sqrt((b.mean(x*x)-b.mean(x)**2)*(b.mean(t*t)-b.mean(t)**2))
    print('P8 supplementary tests on the last 120 starts. Independent of P1–7 reporting.')
    b.emit('r0 pressure correlation',correlation(xs[:,13],y[:,0]),hi=-.5,estimate=True)
    b.emit('r2048 pulse spread correlation',correlation(xs[:,12],y[:,1]),hi=0,estimate=True)
    b.emit('r2048 weights correlation',correlation(yhat[:,2,1],y[:,1]),lo=.15,estimate=True)
    for r,lim in enumerate((.6,1.)):
        err=(yhat[:,:,r]-y[:,r,None])**2
        b.emit(['r0','r2048'][r]+' weights MSE/intercept',b.mean(err[:,2])/b.mean(err[:,0]),hi=lim,estimate=True)
    b.finish()
    print('Descriptive competitors')
    for r,t in enumerate(('r0','r2048')):
        err=(yhat[:,:,r]-y[:,r,None])**2
        b.emit(t+' pulse spread corr',correlation(xs[:,12],y[:,r]),estimate=True)
        b.emit(t+' pressure corr',correlation(xs[:,13],y[:,r]),estimate=True)
        for k,label in enumerate(('intercept','sign','weights','pressure+sign','all','pulse+sign','column+sign','simple')):
            name=t+' '+label
            b.emit(name+' squared error',err[:,k])
            b.emit(name+' sign match',.5*(1+np.sign(yhat[:,k,r]*y[:,r])))
            if k:
                b.emit(name+' corr',correlation(yhat[:,k,r],y[:,r]),estimate=True)
                b.emit(name+' MSE/intercept',b.mean(err[:,k])/b.mean(err[:,0]),estimate=True)
            if k>1:
                b.emit(name+' MSE/sign',b.mean(err[:,k])/b.mean(err[:,1]),estimate=True)
        for name,m in [('neg',c.neg[first:]),('pos',~c.neg[first:])]:
            b.emit(t+' all minus sign squared err '+name,err[:,4]-err[:,1],mask=m)


if __name__=='__main__':
    if 'report' in sys.argv:
        from report import Cohort,Resample
        from panel import full
        d=full('raw8192')
        validate(Resample(len(d['j'])-40,2459003),Cohort(8192,d,full('panels')['8192']))
    else:
        development()
