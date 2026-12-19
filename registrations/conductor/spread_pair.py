from spread_smooth import *
from experiments import gate_jumps as gate

def normals(w,x,sc,U,m=1536,seed=874909,block=128):
    # Systematic samples from the crossing-count and jump-energy measures before projection.
    rng=np.random.default_rng(seed)
    d,n=len(w.Wi),len(w.Wo)
    k=d*(d+1)
    h=field.states(w,x)[0]
    mass=[];directions=[];site=[]
    for t in range(1,n):
        for j in range(0,len(x),block):
            sl=slice(j,j+block)
            b,l,f=jumps.boundaries(w,x[sl],h[:,sl],t)
            a=b*sc[:k];length=np.linalg.norm(a,axis=1)
            z=f*length/len(x);ii=z>0
            mass.append(np.stack([z[ii],z[ii]*(l[ii]*length[ii])**2],1))
            directions.append(a[ii]/length[ii,None])
            site.append(np.flatnonzero(ii)%d+t*d)
    weights=np.concatenate(mass)
    sites=np.concatenate(site)
    cum=np.cumsum(weights,axis=0)
    offsets=np.cumsum([0]+list(map(len,site)))
    def draw(part):
        inds=np.searchsorted(cum[:,part],cum[-1,part]*((np.arange(m)+rng.uniform())/m))
        q=np.concatenate([u[inds[(inds>=lo)&(inds<hi)]-lo] for u,lo,hi in zip(directions,offsets,offsets[1:])])
        return sites[inds],cum[-1,part]/m,q@U[:k]
    return draw(0),draw(1)

def example(s,age,fixed=False,order=10,m=1536):
    z=(16,10)
    if s<871000:q=np.load(datafile(s,z))['states'][ages.index(age)]
    elif s<875000:q=cut(s,z)
    else:raise ValueError('pilot')
    sc=response.scale(q[2],age)
    H=response.curvature(field.unpack(q[0],*z),panel(10,871400,12)[0])[0]
    lam,U=response.modes(H,sc)
    dt=response.rates(16,age,64)
    g,t=initial(q,z,s)
    a=update(q,g,dt[0],age+1)
    b=update(q,t,dt[0],age+1)
    w=field.unpack(a[0],*z)
    Q=normals(w,panel(10,871500,order)[0],sc,U,m)
    return q,a,b,dt,sc,H,lam,U,Q

def waves(lam,dt,age):
    return response.propagate(lam,dt[1:],age+1,np.ones_like(lam),np.full_like(lam,-(1-.9**(age+1))/dt[0]))

def sign_set(Q,z,v,rng,num=256,count=4):
    u=v[:count]*z
    (c,mc,C),(j,mj,J)=Q
    d=len(z)
    W=u.T@u
    # candidate spectral signs optimizing squared overlap, plus fixed point for L1
    Vj=(J.T@J)*W;Vc=(C.T@C)*W
    Vj=Vj/Vj.trace();Vc=Vc/Vc.trace()
    start=rng.choice([-1.,1.],(num,d))
    ext=[start]
    for li in [Vj,Vc,Vj-Vc,Vc-Vj]:
        q=li.diagonal()
        A=li-np.diag(q)
        for x in [start[:12],np.where(np.linalg.eigh(A)[1][:,-4:].T>0,1.,-1.)]:
            a=x.copy()
            for _ in range(6):
                y=(a@A)
                a=np.where(y>0,1.,-1.)
            ext.append(a)
    signs=np.concatenate(ext)
    def scores(M):
        total=0.
        for k in range(count):total+=np.abs((signs*u[k])@M.T).sum(1)
        return total
    f=scores(C);p=scores(J)
    m0=np.median(f[:num]);m1=np.median(p[:num])
    f/=m0;p/=m1
    # Same predicted crossing count, opposite predicted jump strength.
    keep=(f>.94)&(f<1.06)
    jhi=np.argmax(np.where(keep,p,-1))
    jlo=np.argmin(np.where(keep,p,np.inf))
    # Same predicted jump energy, opposite predicted counts.
    keep=(p>.94)&(p<1.06)
    chi=np.argmax(np.where(keep,f,-1))
    clo=np.argmin(np.where(keep,f,np.inf))
    pick=np.array([jhi,jlo,chi,clo,np.argmax(p),np.argmin(p),0])
    return signs[pick]*z,f[pick],p[pick],m0*mc,m1*mj

def explore(s,age,subset):
    q,a,b,dt,sc,H,lam,U,Q=example(s,age,m=1024)
    seed=(b[0]-a[0])/sc@U
    scale=np.linalg.norm(seed); v=waves(lam,dt,age)
    rng=np.random.default_rng(s+11000000)
    out=[]
    for name in subset:
        if name=='natural':z=seed
        elif name=='flat':z=np.ones(432)
        elif name=='slow':z=(dt[0]*lam<.25).astype(float)
        elif name=='middle':z=((dt[0]*lam<.4)&(dt[0]*lam>.002)).astype(float)
        elif name=='fast':z=(dt[0]*lam>.03).astype(float)
        elif name=='normal':
            j,m,X=Q[1];z=np.linalg.eigh(X.T@X)[1][:,-1]
        elif name=='residue':
            j,m,X=Q[1];K=X.T@X;M=(dt[0]*lam<.25)
            z=np.linalg.eigh(K*M[:,None]*M)[1][:,-1]
        elif name=='flat80':
            z=np.zeros(432);z[:80]=1.
        else:raise ValueError(name)
        z=z/np.linalg.norm(z)*scale
        trend=(v*z)**2@lam
        signs,f,p,m0,m1=sign_set(Q,z,v,rng,num=192,count=4)
        print(s,age,name,'norm',round(scale,6),'H@4,16',trend[[3,15]].round(6),'mph',round(m0*1024,1),round(m1,1),'count',f.round(2),'energy',p.round(2),flush=True)
        out.append(np.array([f,p]))
    return np.stack(out)
if __name__=='__main__':
    tic=process_time();n=int(sys.argv[1])
    names=('natural','flat','slow','middle','fast','normal','residue','flat80')
    for s in range(865000,865000+n):
        for age in (ages0 if n>1 else [4096]):
            explore(s,age,names)
            print('time',process_time()-tic)
