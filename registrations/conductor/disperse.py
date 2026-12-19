from spread_opt import *
from experiments import gate_jumps as gj
from scipy.special import ndtr
DR=80
def prepare(q,s,age,z=(16,10),order=10,m=1536,r=80):
    d,n=z
    g,b=initial(q,z,s)
    dt=response.rates(d,age,64)
    rate=dt[0]
    starts=np.stack([update(q,g+alpha*(b-g),rate,age+1) for alpha in [0.,1.,.0625,1/1024,1/4096,1/16384]])
    a=starts[0]
    w=field.unpack(a[0],d,n)
    sc=response.scale(a[2],age+1)
    H=response.curvature(w,gj.panel(10,874940,12))[0]
    lam,U=response.modes(H,sc)
    v=waves(lam,dt,age)
    assert np.all(np.isfinite(v))
    seed0=-rate*((starts[1,1]-a[1])*sc)@U/(1-.9**(age+1))
    seedamp=np.linalg.norm(seed0)
    # same total norm, uniform power on leading r modes, gradient added with common v
    x=gj.panel(10,874945,order)
    design=normals(w,x,sc,U,m,874946)
    selected,st,_=paired(design,U,sc,v[:1,:r],r,s+21000000+age,passes=4,flex=.25)
    modes0=selected*seedamp/np.sqrt(r)
    offset=modes0@U[:,:r].T
    spec=np.tile(a,(len(offset),1,1))
    spec[:,0]+=offset*sc/16
    spec[:,1]-=offset/sc/(16*rate)*(1-.9**(age+1))
    shapes=np.stack([np.linalg.norm(spec[:,0]-a[0],axis=1),np.linalg.norm(spec[:,1]-a[1],axis=1),st[0],st[1]],1)
    # confirmation on a second quadrature panel
    Q=normals(w,gj.panel(10,874947,order),sc,U,m,874948)
    first=np.concatenate([starts[1:],spec])
    basis=np.stack([(first[:,0]-a[0])/sc@U,((first[:,1]-a[1])*sc)@U],1)
    mu=np.stack([response.propagate(lam,dt[1:],age+1,*e) for e in basis])
    eq=(mu[5:]**2)@lam
    np.testing.assert_allclose(eq,np.broadcast_to(eq[0],eq.shape),atol=2.e-15,rtol=1.e-9)
    return a,first,dt,sc,H,lam,U,Q,basis,mu,shapes

def mean_law(v,Q,lam):
    a,m,C=Q[0];b,k,J=Q[1]
    c=np.abs(v@C.T)*m;j=np.abs(v@J.T)*k
    local=np.stack([c.sum(-1),j.sum(-1),j@((J**2)@lam)],axis=-1)
    return local

def path_stats(lam,dt,age,Q,mu,batch=1024,r=80,mode='full',extra=1.,store=False,only=0):
    # Accumulate the effect of random gradient changes about the deterministic orbit.
    site,m,X=Q[1];U=X[:,:r];l=lam[:r]
    slopes=mu@X.T
    linear=mu**2@lam
    cov=np.zeros((r,r));vel=cov.copy();cross=cov.copy()
    keep=[];out=[[linear[0],0.,0.,0.]]
    for i,e in enumerate(dt[1:],2):
        v=slopes[i-2]
        var=np.einsum('ij,ij->i',U@cov,U)
        activation=conv(v,var) if mode!='direct' else np.abs(v)
        weight=m*extra/batch*activation
        if only and i>only:weight*=0.
        if mode=='diag':S=np.diag(weight@(U**2))
        else:S=U.T@(weight[:,None]*U)
        t=l[:,None]*cross
        vel=.81*vel+.09*(t+t.T)+.01*(l[:,None]*cov*l+S)
        vel=(vel+vel.T)*.5
        nx=.9*cross+.1*cov*l
        d=1-.001*e;eta=e/(1-.9**(age+i))
        cov=d*d*cov-d*eta*(nx+nx.T)+eta**2*vel
        cov=(cov+cov.T)*.5
        cross=d*nx-eta*vel
        noise=cov.diagonal()@l
        out.append([linear[i-1]+noise,noise,np.trace(cov),np.trace(S)*batch])
        if store and i in (4,16,64):keep.append(cov.copy())
    if store:return np.stack(out),np.stack(keep)
    return np.stack(out)

def local_data(w,first,sc,H,x):
    y=x.argsort(1,kind='stable')[:,-2]
    h,p,mask=jumps.residuals(w,x,y)
    out=[]
    for z in first:
        v=field.unpack(z[0],16,10)
        H1,P1,F1=jumps.residuals(v,x,y)
        c=(mask!=F1).sum((0,2))
        i=np.flatnonzero(c)
        if len(i):
            args=v,x[i],H1[:,i],P1[i]
            delta=jumps.rows(*args,F1[:,i])-jumps.rows(*args,mask[:,i])
            impact=delta*(sc*sc)
            out.append([c.sum(),np.einsum('ij,ij->',delta,impact),np.einsum('ij,ij->',impact@H,impact)])
        else:out.append(np.zeros(3))
    return np.stack(out)
def suffix(a,initial,dt,age,sc,H,s,trial,spec_control=True,batch=1024):
    # first = ordinary (full, 1/16, 1/1024, 1/4096, 1/16384) and six spectrally matched edits
    pieces=list(range(11))+([1]+list(range(5,11))+list(range(5,11)) if spec_control else [])
    arms=[initial[i] for i in pieces]
    rng=np.random.default_rng(s+31000000+age*10+trial*1000000)
    counts=np.zeros((len(dt)-1,len(pieces)),int)
    traj=np.zeros((len(dt),len(pieces)+1,432))
    traj[0,0]=a[0];traj[0,1:]=np.stack(arms)[:,0]
    for i,rate in enumerate(dt[1:],2):
        x,y=gj.batch(10,rng,batch)
        left=field.unpack(a[0],16,10)
        h,p,f=jumps.residuals(left,x,y)
        a=gj.update(a,jumps.gradient(left,x,h,p,f),rate,age+i)
        traj[i-1,0]=a[0]
        for j,st in enumerate(arms):
            q=field.unpack(st[0],16,10)
            ht,pt,ft=jumps.residuals(q,x,y)
            c=(ft!=f).sum()
            if (12<=j<18) or j==11 or (j>=18 and i>2):ft=f
            counts[i-2,j]=c
            arms[j]=gj.update(st,jumps.gradient(q,x,ht,pt,ft),rate,age+i)
            traj[i-1,j+1]=arms[j][0]
    return traj,counts
def pilot(s,age,rep=2,rows=8192):
    fn=spath/f'pair-pilot-{s}-{age}.npz'
    if fn.exists():return
    q=np.load(datafile(s,(16,10)))['states'][ages.index(age)]
    a,first,dt,sc,H,lam,U,Q,basis,mu,shape=prepare(q,s,age)
    local=mean_law(mu,Q,lam)
    energy=np.stack([path_stats(lam,dt,age,Q,u) for u in mu])
    single=np.stack([path_stats(lam,dt,age,Q,u,only=2) for u in mu])
    x=np.random.default_rng(s+41000000+age).normal(size=(rows,10))
    obs=sum(local_data(field.unpack(a[0],16,10),first,sc,H,x[i:i+1024]) for i in range(0,len(x),1024))/len(x)
    data=[]
    for j in range(rep):
        path,count=suffix(a,first,dt,age,sc,H,s,j)
        def measure(x):
            X=x.reshape(-1,432)
            return np.sum((X@H)*X,axis=1).reshape(x.shape[:-1]).T
        actual=measure(path[:,1:]-path[:,:1])
        residual=measure(path[:,1:12]-path[:,:1]-(mu@U.T*sc).transpose(1,0,2))
        free=measure(path[:,6:12]-path[:,13:19]);isolated=measure(path[:,19:]-path[:,13:19])
        data.append((actual,residual,free,isolated,count.T))
    params=dict(zip(('actual','residual','free','isolated','count'),map(np.stack,zip(*data))))
    save(fn,shape=shape,local=local,obs=obs,energy=energy,single=single,peak=dt.max()*lam[0],**params)
def compare(g,age):
    z=[dict(np.load(spath/f'pair-pilot-{s}-{age}.npz')) for s in g]
    d={k:np.stack([t[k] for t in z]) for k in z[0]}
    mean=lambda v:np.round(v.mean(0),3)
    ratios=lambda v:np.round(v.mean(0)[::2]/v.mean(0)[1::2],3)
    print('age',age,'n',len(g),'peak',d['peak'].max(),'scale mismatch',np.round(np.median(abs(np.log(d['shape'][:,::2,:2]/d['shape'][:,1::2,:2])),0),3))
    for i in range(3):
        zz=d['local'][:,5:,0,i];yy=d['obs'][:,5:,i]
        print('local',i,'pred',ratios(zz),'truth',ratios(yy),'bias',np.round(zz.mean(0)/yy.mean(0),3))
    y=d['actual'].mean(1);res=d['residual'].mean(1);free=d['free'].mean(1);one=d['isolated'].mean(1)
    f=d['energy'];g=d['single']
    for lo,hi in [(1,2),(1,4),(4,16),(16,64)]:
        m=lambda x:x[:,:,lo:hi].mean(-1)
        target=m(y);pred=m(f[...,0])
        print('through',hi,'ratios natural full,16',np.round(pred.mean(0)[:2]/target.mean(0)[:2],2),'spec energy',ratios(pred[:,5:]),ratios(target[:,5:11]),'F',ratios(target[:,12:18]))
        print('     noise',ratios(m(f[:,5:,:,1])),ratios(m(res[:,5:])),ratios(m(free)),'one',ratios(m(g[:,5:,:,1])),ratios(m(one)))
    print('hazard by +64',np.round((d['count'][:,:,2:5].sum(-1)>0).mean((0,1)),3),np.round((1-np.exp(-1024*d['local'][:,2:5,:-1,0].sum(-1))).mean(0),3))
if __name__=='__main__':
    k=int(sys.argv[1])
    g=range(865000,865000+k)
    tic=process_time()
    for age in ages0 if k>1 else [4096]:
        for s in g:
            pilot(s,age)
            print('done',s,age,process_time()-tic,flush=True)
        compare(g,age)
