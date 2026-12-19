from carrier_predict import *
from scipy.stats import norm
from az import response
from experiments import gate_jumps
PANEL=panel(10,1024,877050)
DEF=(16,10)
def scale(z):
    return field.pack((z,z[:,None]/z,z[None,:]**-1*np.ones((10,16))))
def mobility(i,j,alpha):
    z=np.ones(16)
    z[i]=2.**alpha;z[j]=1./z[i]
    return 1./scale(z)
def part(m,section):
    u=m.copy()
    if section=='full':return u
    # R_ij has both a row and a column factor
    a,r,o=field.unpack(m,*DEF)
    I=np.ones(16);R=np.ones((16,16));O=np.ones((10,16))
    if 'a' in section:I=a
    if 'r' in section:R=R*a[:,None]
    if 'c' in section:R=R/a
    if 'o' in section:O=o
    if 'x' in section:np.fill_diagonal(R,1.)
    return field.pack((I,R,O))
def signal(p,x=PANEL):
    a,r,o=w=field.unpack(p,*DEF)
    h=field.states(w,x)[0]
    on=h[1:]>0
    z=h[1:]/abs(a)
    T=-(h[:-1]@r.T)/a
    mu=ndtr(-T)
    phi=np.exp(-T**2/2)/np.sqrt(2*np.pi)
    mass=(mu-T*(phi-mu*T)).clip(0)
    avg=lambda v:v.mean((0,1))
    E=avg(mass);P=avg(mu);mean=avg(phi-mu*T)
    inc=np.diff(np.pad(np.maximum.accumulate(x.clip(0),axis=1),((0,0),(1,0))),axis=1).T
    record=np.r_[np.zeros_like(inc[:1]),np.cumsum(inc,0)[:-1]]
    table=dict(corr=P/np.sqrt((E-mean**2).clip(1.e-14)),leverage=np.sqrt(P/E.clip(1.e-14)),
      size=a,relu=-E,instant=-avg((inc[:,:,None]-z)**2),theta=-avg(T*T),
      veto=(o[:-1].mean(0)-o[-1])*a,open=P,past=-avg(abs(T)),diag=-r.diagonal(),
      error=-avg(abs(mu-ndtr(-record[:,:,None]))),mass=-(h[1:]**2).mean((0,1)))
    return {k:np.where(a>0,v,-np.inf) for k,v in table.items()}
def candidate(p,key='leverage'):
    return (-signal(p)[key]).argsort(kind='stable')[:2]
def ordinary(s,age):
    if age==0:
        w=zoo.flat(zoo.initialize(s))
        return np.stack([w,np.zeros_like(w),np.zeros_like(w)])
    f=root.parent/'native'/f'prefix_{s}_16_10.npz'
    return np.load(f)['states'][[512,1024,2048,4096,8192,16384].index(age)]
@cache
def design(method):
    if method=='blind':return None
    step,fn=bf.batches(method)
    return [fn(10,j) for j in range(4096//step)]
def integrate(state,age,move,stops,method='P',teacher='N',every=2):
    # approximation in original coordinates. Weight decay is invariant in the original coordinates.
    p,m,v=state.copy()
    ends=stops[-1]
    rates=response.rates(16,age,ends-age)
    design0=design(method)
    out=[]
    b1=.9**every;b2=.999**every
    for i in range(0,len(rates),every):
        t=age+i+every
        x,targets,ref=design0[(i//every)%len(design0)]
        g,_=field.direction(field.unpack(p,*DEF),(x,targets,ref),teacher)
        m=b1*m-(1-b1)*g;v=b2*v+(1-b2)*g*g
        step=(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8/move)
        p-=rates[i:i+every].sum()*(move*step+.001*p)
        if t in stops:out.append(p.copy())
    return np.stack(out)
def preflight():
    rng=np.random.default_rng(877051)
    state=ordinary(865000,1024)
    j,k=candidate(state[0])
    for alpha in (1.,-.5,0.):
        m=mobility(j,k,alpha)
        H=1/m
        np.testing.assert_allclose(m,part(m,'arco'))
        y=signal(state[0]);z=signal(state[0]*H)
        for key in ('corr','leverage','instant','veto','relu','theta','open','past','diag','error'):
            np.testing.assert_allclose(y[key],z[key],rtol=1.e-12,atol=1.e-13)
        a,b=field.states(field.unpack(state[0],*DEF),PANEL)
        f,g=field.states(field.unpack(state[0]*H,*DEF),PANEL)
        np.testing.assert_allclose(a*H[:16],f,atol=1.e-12)
        np.testing.assert_allclose(b,g,atol=1.e-12)
        np.testing.assert_array_equal(a>0,f>0)
        moved=state*np.stack([H,m,m*m])
        t0=[1040,1152]
        p=integrate(moved,1024,np.ones(432),t0)
        q=integrate(state,1024,m,t0)
        np.testing.assert_allclose(p,q*H,atol=1e-13)
        print('gauge',alpha,'ok',abs(p-q*H).max(),flush=True)
    base=ordinary(865000,0)
    z=integrate(base,0,np.ones(432),[1024])
    step,fn=bf.batches('P')
    a=field.forecast(field.unpack(base[0],16,10),'N',[1024],block=step,design=fn,seed=0)
    print('prior',abs(z-a).max(),flush=True)
    np.testing.assert_allclose(a,z,atol=1e-10)
def pilot(s,age,times,arms,key='leverage'):
    state=ordinary(s,age)
    j,k=candidate(state[0],key)
    guesses=[]
    for alpha,mode in arms:
        M=mobility(j,k,alpha)
        v=part(M,mode)
        out=integrate(state,age,v,times)
        guesses.append(out)
    return np.array([j,k]),np.stack(guesses)
def printout(js,B,arms,times):
    n=len(js)
    print('series',n,'arms',arms,'times',times)
    for age in range(len(times)):
        table=[[signal(step[age],PANEL[:256]) for step in model] for model in B]
        for name in ['corr','leverage','size','instant','veto','error']:
            d=np.array([[v[name] for v in p] for p in table])
            pred=d.argmax(2)
            first=(pred==js[:,:1]).sum(0)
            second=(pred==js[:,1:]).sum(0)
            switch=(pred!=pred[:,:1]).sum(0)
            print(times[age],name,'first',first,'second',second,'switch',switch,flush=True)
def collect(n,age=1024,key='leverage'):
    times=[2048,3072,4096] if age<2048 else [3072,4096]
    arms=[(0,'full'),(1,'full'),(-1,'full'),(1,'arx'),(-1,'arx'),(1,'cox'),(-1,'cox')]
    rows=[]
    tic=process_time()
    for i in range(n):
        file=root/f'move-{age}-{i}-{key}.npz'
        if not file.exists():
            j,B=pilot(865000+i,age,times,arms,key)
            np.savez(file,j=j,B=B)
        else:
            f=np.load(file);j,B=f['j'],f['B']
        rows.append((j,B))
        print(age,i,'pair',j,'cpu',process_time()-tic,flush=True)
    js,B=map(np.stack,zip(*rows))
    printout(js,B,arms,times)
if __name__=='__main__':
    if sys.argv[1]=='smoke':preflight()
    else:collect(int(sys.argv[1]),int(sys.argv[2]))
