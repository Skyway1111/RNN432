"""Local linearization of an oscillating readout after the first overshoot."""
import sys
import time
from base import *
from paths import sustained,support

ARMS=('N','fast','slow','matchedFast','matchedSlow','Efast','Eslow','Lfast','Lslow',
      'rate2','rateHalf','vQuarter','v4','eraseD','frozen')
BETAS=np.full((len(ARMS),8),.9)
BETAS[[1,3],D]=.80
BETAS[[2,4],D]=.95
BETAS[5:7,E]=(.8,.95)
BETAS[7:9,L]=(.8,.95)
RATE=np.ones_like(BETAS)
RATE[:,D:]=2
RATE[[3,4,9,10],D]=[1,4,4,1]
VF=np.ones(len(ARMS))
VF[[11,12]]=[.25,4]

def items(base,z):
    out=[]
    for i,k in enumerate(np.where(base['take'])[0]):
        for j in range(2):
            p=z['land'][i,j,6]
            if p>16384:continue
            h=int(z['long'][i,j,0])
            s=z['window'][i,j,0,1]
            if 0<h<1024 and s[0,A]<0 and s[0,B]>0 and s[0,L]>1 and s[0,D]>0 and s[0,E]<0:
                out.append((int(base['seed'][k]),j+10,int(base['t'][k])+int(p)+h,s))
    return out

def steady(w):
    # Positive readout curvature makes bisection sufficient.
    u=w.copy()
    low=np.full(len(w),-8.)
    high=np.full(len(w),8.)
    for _ in range(36):
        u[:,D]=(low+high)/2
        g=moments(u,True)[0][:,D]
        low=np.where(g<0,u[:,D],low)
        high=np.where(g<0,high,u[:,D])
    return (low+high)/2

def curvature(w):
    v=w.copy();v[:,D]+=1e-5
    hi=moments(v,True)[0][:,D]
    v[:,D]-=2e-5
    return (hi-moments(v,True)[0][:,D])/2e-5

def static_clock(s,t,fixed=False):
    n=len(s)
    w=np.repeat(s[:,0,None,:],len(ARMS),axis=1)
    m=np.repeat(s[:,1,D,None],len(ARMS),axis=1)
    m[:,13]=0
    v=s[:,2,D,None]*VF
    d=[w[:,:,D].copy()]
    for i in range(32):
        mean,_,sq=moments(w.reshape(-1,8))
        g=mean[:,D].reshape(v.shape)
        b=BETAS[:,D]
        lr=eta(t+i)
        m=b*m+(1-b)*g
        if not fixed:
            v=.999*v+.001*sq[:,D].reshape(v.shape)
        w[:,:,D]=(1-.001*lr)*w[:,:,D]-lr*RATE[:,D]*m/(np.sqrt(v/(1-.999**(t+i+1)))+1e-8)
        d.append(w[:,:,D].copy())
    delta=np.diff(np.stack(d),axis=0)
    high=np.concatenate([np.ones_like(delta[:1],bool),delta[:-1]>0])&(delta<0)
    peaks=np.sort(np.where(high,np.arange(32)[:,None,None],33),axis=0)
    return np.where(peaks[1]<33,peaks[1]-peaks[0],33)

def forecast(jobs):
    keys=np.array([v[:3] for v in jobs])
    s=np.stack([v[3] for v in jobs])
    w=s[:,0].copy()
    root=steady(w)
    here=curvature(w)
    w[:,D]=root
    res=moments(w,True)[0][:,D]
    h=curvature(w)
    t=keys[:,2,None]
    lr=eta(t)
    scale=lr*RATE[:,D]/(np.sqrt(s[:,2,D,None]*VF[None]/(1-.999**t))+1e-8)
    b=BETAS[:,D]
    decay=1-.001*lr
    def period(curv):
        c=(decay+b-(1-b)*curv[:,None]*scale)/(2*np.sqrt(b*decay))
        return np.minimum(33.,2*np.pi/np.arccos(c.clip(-1,1-1e-10)))
    def second(x):
        a=abs(w[:,A])
        return ((x*x+a*a)*(np.pi/2+np.arctan2(x,a))+x*a)/(2*np.pi)
    upper=.25*(second(-w[:,A]*w[:,L])+second(w[:,B]*w[:,J]))
    w[:,D]=0
    zero=curvature(w)
    return dict(key=keys,state=s,root=root,res=res,h=h,here=here,period=period(h),direct=period(here),
                upper=period(upper),zero=period(zero),adaptive=static_clock(s,t),fixed=static_clock(s,t,True))

def run(s,t,gen,steps):
    z=np.repeat(s[None],len(ARMS),axis=0)
    z[:,2,D]*=VF
    z[13,1,D]=0.
    hist=np.empty((steps+1,len(ARMS),3,8))
    hist[0]=z
    x=gen.standard_normal((steps,2,1024))
    rate=eta(t+np.arange(steps))
    for k,lr in enumerate(rate):
        w,m,v=z.transpose(1,0,2)
        g=gradient(w,x[k:k+1])[:,0,:8]
        beta=BETAS if k<64 else .9
        r=RATE if k<64 else RATE[0]
        m[:]=beta*m+(1-beta)*g
        v[:]=.999*v+.001*g*g
        w[:]=(1-.001*lr)*w-lr*r*m/(np.sqrt(v/(1-.999**(t+k+1)))+1e-8)
        if k<64:
            z[-1,:,:D]=s[:,:D]
            z[-1,:,E]=s[:,E]
        hist[k+1]=z
    return hist

def features(path):
    a,b,c,k,l,j,d,e=path[:,0].T
    diff=np.diff(d[:33])
    peaks=np.flatnonzero((np.r_[True,diff[:-1]>0])&(diff<0))
    low=np.flatnonzero((np.r_[False,diff[:-1]<0])&(diff>0))
    def gap(u):
        return u[1]-u[0] if len(u)>=2 else 33
    return np.array([gap(peaks),gap(low),len(peaks),first(d<=0),sustained(d>0)[0],
                     (d[:32]>0).sum(),(d[:64]>0).sum(),first(a>=0),
                     support(path[64,0]),support(path[-1,0]),np.sum(np.diff(d[:65])**2)])

def test(job):
    seed,source,t,s=job
    out=[]
    for stage in (60,61):
        p=run(s,t,np.random.default_rng([seed,stage,source]),192)
        out.append(dict(f=np.stack([features(v) for v in p.transpose(1,0,2,3)]),
                        d=p[:65,:,0,D].T,w=p[[1,8,32,64,192],:,0].transpose(1,0,2)))
    return dict(key=np.array(job[:3]),**stack(out))

def report_simple(x,y):
    f=y['f']
    for k,name in enumerate(ARMS):
        pred=x['period'][:,k]
        real=f[:,:,k,0]
        print(name,'n, medpred, medobs, meanobs, MAE, vs median, MAE here, early positives, first exit, 2 peaks',
              len(real),np.round([np.median(pred),np.median(real),np.mean(real),abs(pred[:,None]-real).mean(),
              abs(np.median(real)-real).mean(),abs(x['direct'][:,k,None]-real).mean(),
              f[:,:,k,5].mean(),f[:,:,k,3].mean(),np.mean(real<33)],3))
    print('max residual',abs(x['res']).max())

def acquire(jobs):
    start=time.process_time()
    rows=[]
    for i in range(0,len(jobs),8):
        rows.extend(parallel(test,jobs[i:i+8]))
        if len(rows)%32==0 or len(rows)==len(jobs):
            print('ring',len(rows),'CPU',round(time.process_time()-start,2),flush=True)
    return stack(rows)

def audit_ring(job):
    seed,source,t,s=job
    from audit import torch_grad,move
    gen=lambda:np.random.default_rng([seed,60,source])
    r=run(s,t,gen(),192)
    base=native(s,t,t+8,gen(),True)
    limit=abs(r[:9,0]-base).max()
    xy=gen().standard_normal((192,2,1024))
    for i in (0,1,10,63,64,65,191):
        for j in range(len(ARMS)):
            z=r[i,j]
            g=torch_grad(z,xy[i])
            w=move(z,g,t+i)
            if i<64:
                lr=eta(t+i)
                w[1]=BETAS[j]*z[1]+(1.-BETAS[j])*g
                w[0]=(1-.001*lr)*z[0]-lr*RATE[j]*w[1]/(np.sqrt(w[2]/(1-.999**(t+i+1)))+1e-8)
                if j==len(ARMS)-1:
                    w[:,:D]=s[:,:D]
                    w[:,E]=s[:,E]
            limit=max(limit,abs(w-r[i+1,j]).max())
    print('ring max error, native through 8 + autograd local updates all arms',limit)
    assert limit<1e-8

if __name__=='__main__':
    from forks import datasets
    jobs=items(*datasets())
    if sys.argv[1]=='forecast':
        save(ROOT/'ringpred.npz',forecast(jobs))
    elif sys.argv[1]=='run':
        save(ROOT/'ring.npz',acquire(jobs))
    else:
        exact(load(ROOT/'ringpred.npz'),forecast(jobs))
        obs=load(ROOT/'ring.npz')
        for k in (0,len(jobs)//2,len(jobs)-1):
            row=test(jobs[k])
            exact(row,{name:obs[name][k] for name in row})
        audit_ring(jobs[0])

def report(x,y,poles):
    from metrics import Panel,bound,edits_table
    np.testing.assert_array_equal(x['key'],y['key'])
    print('\nReadout oscillation after an observed D>0. Eligibility conditional on one native trajectory.')
    print('Fresh paired 192-step futures from that state. Identify first two discrete local peaks through step 31.')
    report_simple(x,y)
    f=y['f'];n=len(f)
    panel=Panel(np.repeat(x['key'][:,0],2))
    pop=Panel(x['key'][:,0])
    actual=f[:,:,:,0]
    print('Mean absolute errors by arm',ARMS)
    for label in ('period','direct','zero','upper','adaptive','fixed'):
        print(label,np.abs(x[label][:,None]-actual).mean((0,1)))
    v=actual[:,:,0]
    e=abs(v-x['period'][:,0,None])
    rival=abs(v-np.median(v))
    bound('P8 native period absolute error',panel.value('native peak gap MAE',e),'<',1.7)
    bound('P8 compared to common gap',panel.value('MAE reduction fraction',rival-e,den=rival),'>',.20)
    panel.value('period minus current curvature MAE',e-abs(v-x['direct'][:,0,None]))
    panel.value('period minus zero-readout curvature MAE',e-abs(v-x['zero'][:,0,None]))
    panel.value('period minus upper bound MAE',e-abs(v-x['upper'][:,0,None]))
    print('natural D optimum and C pressure signatures',np.quantile(x['root'],[0,.1,.5,.9,1]))
    print('column means gap, trough gap, peaks, first D<=0, sustained D, D positive count 32 and 64, first A>=0, Y at 64 and 192, squared D travel at 64')
    for k,name in enumerate(ARMS):
        print(name,f[:,:,k].mean((0,1)))
    for hi,lo in ((2,1),(4,3),(6,5),(8,7),(10,9),(12,11)):
        gap=actual[:,:,hi]-actual[:,:,lo]
        pred=x['period'][:,hi]-x['period'][:,lo]
        contrast=panel.value(ARMS[hi]+' minus '+ARMS[lo]+' peak gap',gap)
        pop.value('predicted gap',pred)
        panel.value('MAE of contrast',abs(gap-pred[:,None]))
        panel.value('ordered longer as predicted',gap>0)
        if hi==2:
            bound('P8 slow vs fast gap',contrast,'>',3)
        elif hi in (4,6,8):
            bound('P8 small '+ARMS[hi]+' gap',abs(contrast),'<',1.8 if hi==4 else .75)
        elif hi==10:
            bound('P8 rate contrast',contrast,'>',3)
        else:
            bound('P8 v contrast',contrast,'>',1.5)
        panel.value('D positive occupancy shift through step 31',(f[:,:,hi,5]-f[:,:,lo,5])/32)
        panel.value('sustained D onset delay',f[:,:,hi,4]-f[:,:,lo,4])
    for k,name in enumerate(('early peak clock','first D return','persistent D')):
        col=(0,3,4)[k]
        panel.value('frozen minus N '+name,f[:,:,-1,col]-f[:,:,0,col])
    for k in (0,11,12,14):
        adapt=abs(actual[:,:,k]-x['adaptive'][:,k,None])
        fixed=abs(actual[:,:,k]-x['fixed'][:,k,None])
        panel.value('fixed minus adaptive scalar MAE '+ARMS[k],fixed-adapt)
    p=np.repeat(poles[np.searchsorted(poles[:,0],x['key'][:,0]),1].astype(int),2)
    np.testing.assert_array_equal(y['w'][...,:4,D],y['d'][...,[1,8,32,64]])
    np.testing.assert_array_equal(support(y['w'][...,3:,:]),f[...,8:10])
    w=y['w'].reshape(2*n,len(ARMS),5,8)
    for h,lag in enumerate((1,8,32,64,192)):
        edits_table('fast to slow β at step '+str(lag),panel,w[:,1,h],w[:,2,h],p)
