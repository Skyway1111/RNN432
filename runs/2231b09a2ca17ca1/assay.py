"""Shared independent panels for the actual choices, gate identity and lagged slopes."""
from time import process_time
import sys

from cohort import *
from target import targets
from roles import best

AGEGRID = (512,1024,2048,4096,8192,16384,32768,65536)
ROLEKEYS = ('hit','wrong1','wrong3','other','ce','last2','last1','close1','close3',
            'std','pulse','best','positive','threshold','inc','err_c','self','same','gate','sender',
            'pulseplus','incplus','signpulse','gap','neg_error')
DECISION = ('sameC','sameN','sameD','sameA','Cwrong','Nwrong','confC','confN')


class Panel:
    def __init__(self,seed,n):
        self.x = np.random.default_rng(seed).normal(size=(n,10))
        self.i = np.arange(n)
        self.m,self.y,self.t = (-self.x).argsort(1)[:,:3].T
        self.top = self.x[:,:-1].max(1).clip(0)
        self.mlast,self.ylast = self.m==9,self.y==9
        self.nearA = self.x[self.i,self.m]-self.x[self.i,self.y] < .1
        self.nearB = self.x[self.i,self.y]-self.x[self.i,self.t] < .1


def evaluate(w,p):
    a,r,o=w
    h,prob=field.states(w,p.x)
    z=h[-1]@o.T
    y=z.argmax(1)
    m=p.m
    ce = (np.logaddexp.reduce(z,axis=1)-z[p.i,p.y]).mean()
    correct=y==p.y
    hit = [correct.mean(),(y==m).mean(),(y==p.t).mean(),(~(correct|(y==m)|(y==p.t))).mean(),
           ce,correct[p.ylast].mean(),correct[p.mlast].mean(),correct[p.nearA].mean(),correct[p.nearB].mean(),
           z.std(1).mean()]
    gamma,u=impulse.pulse(w)
    rms=np.sqrt(np.mean((gamma-1)**2,axis=1))
    c=best(rms,a>0)
    power=(u[1:]**2).mean(0)*r[c]**2
    power[c]=-1
    sender=power.argmax()
    score=np.sqrt(np.mean((h[-2]@r.T+p.top[:,None]*a)**2,axis=0))/abs(a)
    e=score.argmin()
    negative=best(score,a<0)
    inc=np.sqrt(np.mean((h[-1]-(p.x[:,-1]-p.top).clip(0)[:,None]*a)**2,axis=0))/abs(a)
    d=best(inc,a>0)
    role=[rms[c],rms.min(),float(a[e]>0),score[e],inc[d],score[c],-r[c,c],float(c==d),
          e,sender,c,d,float(a[rms.argmin()]>0),np.partition(score,1)[1]-score[e],score[negative]]
    return np.array(hit+role),y


def active(models,p,arms):
    items,choice=zip(*[evaluate(unpack(w),p) for w in models])
    q=np.array(choice)
    refs = ['C','N','D','A']
    dest=[arms.index(k) if k in arms else 0 for k in refs]
    same=(q[:,None]==q[dest]).mean(2)
    bad=q!=p.y[None]
    wrong=[((q==q[j])&bad).mean(1) for j in dest[:2]]
    total=[(bad&bad[j]).mean(1) for j in dest[:2]]
    return np.column_stack((np.stack(items),same,*wrong,*total))


def slopes(w,p):
    # Derivative of true versus rival margin w.r.t. positively reopening their input gap.
    a,r,o=w
    out=[]
    for k,sgn in [(p.m,-1.),(p.t,1.)]:
        x=p.x.copy()
        x[p.i,k]=x[p.i,p.y]=.5*(x[p.i,k]+x[p.i,p.y])
        dx=np.zeros_like(x)
        dx[p.i,k],dx[p.i,p.y]=-.5*sgn,.5*sgn
        h=np.zeros((len(x),16))
        u=np.zeros_like(h)
        for v,b in zip(x.T,dx.T):
            h=(h@r.T+v[:,None]*a).clip(0)
            u=(u@r.T+b[:,None]*a)*(h>0)
        q=o[p.y]-o[k]
        gap=(q*h).sum(1)
        rate=(q*u).sum(1)
        out.append([rate.mean(),np.median(rate),(rate<0).mean(),abs(gap).mean(),gap.std()])
    return np.array(out)


def ordinary(d,i,repeat=False,tiny=False):
    n=len(d['w'])
    steps=AGEGRID if not repeat else (512,4096,8192,65536)
    steps=[t for t in steps if t in d['steps']]
    arms=list(d['arms'])
    baseline='A' in arms and 'N' in arms
    selected=[a for a in ('N','D','A','B','C','H') if a in arms]
    trace=[]
    jac=[]
    start=process_time()
    for j in range(n):
        s=(2334000 if repeat else TEST)+i+j
        p=Panel([s,0],2048 if tiny else 4096)
        q=Panel([s,0],4096 if tiny else 8192)
        r=Panel([s,2],1024)
        trace.append([active(d['w'][j,:,list(d['steps']).index(t)],q if t in (512,4096) else p,arms) for t in steps])
        if not repeat and baseline:
            jac.append([[slopes(unpack(d['w'][j,arms.index(k),list(d['steps']).index(t)]),r)
                         for k in selected] for t in steps if t in (1024,4096,16384,65536)])
        if (j+1)%16==0: print('assay',i,j+1,'elapsed CPU',round(process_time()-start,2))
    return dict(arms=d['arms'],steps=np.array(steps),keys=np.array(ROLEKEYS+DECISION),
                data=np.stack(trace),slope=np.array(jac),selected=np.array(selected))


def select(d,i,repeat=False,tiny=False):
    n=len(d['w'])
    start=process_time()
    ages=(512,1024) if repeat else (512,1024,2048,4096,8192,16384)
    out=[]
    for j in range(n):
        s=(2334000 if repeat else TEST)+i+j
        x=np.random.default_rng([s,1]).normal(size=(4096 if tiny else 16384,10))
        rows=[]
        for t in ages:
            z=x if t==512 else x[:4096]
            rows.append([targets(unpack(w),z) for w in d['w'][j,:,list(d['steps']).index(t)]])
        out.append(rows)
        if (j+1)%16==0:print('select',i,j+1,'elapsed CPU',round(process_time()-start,2))
    return dict(arms=d['arms'],steps=np.array(ages),mask=d['mask'],data=np.array(out))


def forecast(d,i,repeat=False,tiny=False):
    n=len(d['w'])
    start=process_time()
    arms=('P','Q','lP','lQ','sP','sQ','rP','rQ','hP','hQ','oP','oQ')
    k=[list(d['methods']).index(a) for a in arms]
    out=[]
    for j in range(n):
        s=(2334000 if repeat else TEST)+i+j
        x=np.random.default_rng([s,3]).normal(size=(4096 if tiny else 16384,10))
        out.append([[targets(unpack(w),x if t==0 else x[:4096]) for w in d['w'][j,k,t]]
                    for t in range(2)])
        if (j+1)%64==0:print('expected',i,j+1,'elapsed CPU',round(process_time()-start,2))
    return dict(arms=np.array(arms),steps=d['steps'],mask=d['mask'],data=np.array(out))


def first(d,n):
    return {k:v[:n] if k in ('w','mask') else v for k,v in d.items()}


def dev():
    z=load(CACHE/'dev32_65536.npz')
    z['steps']=np.array([128,512,1024,2048,4096,8192,16384,32768,65536])
    t=ordinary(first(z,3),0,tiny=True)
    print('ordinary',t['data'].shape,t['slope'].shape, np.isfinite(t['data']).all(),'CPU',process_time())
    d=load(CACHE/'color48.npz')
    from target import DATES
    d['steps']=np.array(DATES)
    v=select(first(d,3),0,tiny=True)
    print('select',v['data'].shape,np.isfinite(v['data']).all(),'CPU',process_time())
    q=forecast(first(load(ROOT/'birth.npz'),3),0,tiny=True)
    print('forecast',q['data'].shape,np.isfinite(q['data']).all(),'CPU',process_time())


def acquire(kind,begin,end,repeat=False):
    if kind=='forecast':
        count=128 if repeat else COUNT
        out=forecast(first(load(ROOT/'birth.npz'),count),0,repeat)
        put(ROOT/('expected_repeat.npz' if repeat else 'expected.npz'),**out)
        return
    for i in range(begin,end,GROUP):
        d=load(file(kind,i))
        prompt=ordinary if kind=='main' else select
        q=prompt(d,i,repeat)
        put(file(kind+('_rep' if repeat else '_res'),i),**q)


if __name__=='__main__':
    if sys.argv[1]=='dev':dev()
    else:acquire(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),len(sys.argv)>4)
