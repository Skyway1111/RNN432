from pulse import *
from scipy.special import ndtr,softmax
from functools import cache
arena=outdir.parent/'jump'
arena.mkdir(exist_ok=True)
norm_pdf=1/np.sqrt(2*np.pi)
def state(w,x,force=None):
    a,r,o=w
    h=np.zeros((len(o)+1,len(x),len(a)))
    for j,col in enumerate(x.T):
        t=h[j]@r.T+col[:,None]*a
        h[j+1]=np.maximum(t,0) if force is None else t*force[j]
    return h,h[-1]@o.T
def grad(w,x,h,adj,mask=None):
    a,r,o=w
    dh=adj@o
    D=np.empty((len(x),len(o),len(a)))
    for j in reversed(range(len(o))):
        D[:,j]=dh*((h[j+1]>0) if mask is None else mask[j])
        if j:dh=D[:,j]@r
    inputg=np.einsum('mti,mt->mi',D,x)
    prior=h[:-1].swapaxes(0,1)
    R=D.swapaxes(1,2)@prior
    O=adj[:,:,None]*h[-1,:,None]
    return np.column_stack([inputg,R.reshape(len(x),-1),O.reshape(len(x),-1)])
def section(w,x,h,t,check=False):
    # Force x_t onto every firing boundary. Rows over independent other coordinates.
    a,r,o=w
    n,d=len(o),len(a)
    j=np.tile(np.arange(d),len(x))
    i=np.repeat(np.arange(len(x)),d)
    root=(-h[t]@r.T/a).ravel()
    weight=np.exp(-.5*root**2)*norm_pdf/abs(a[j])
    v=x[i].copy()
    v[:,t]=root
    z=(h[t]@r.T)[i]+root[:,None]*a
    I=np.arange(len(z))
    z[I,j]=0
    u=np.maximum(z,0)
    on=[]
    for l in range(t+1,n):
        u=np.maximum(u@r.T+v[:,l,None]*a,0.)
        on.append(u>0.)
    y=v.argsort(axis=1,kind='stable')[:,-2]
    err=softmax(u@o.T,axis=1)
    err[I,y]-=1.
    back=err@o
    for gates in on[::-1]:back=(back*gates)@r
    jump=back[I,j]
    # Derivative of the clamped preactivation through the shared recurrence
    D=np.zeros((len(j),t+1,d))
    D[I,t,j]=1.
    for k in reversed(range(t)):D[:,k]=(D[:,k+1]@r)*(h[k+1,i]>0)
    U=np.einsum('mtd,mt->md',D,v[:,:t+1])
    G=D.swapaxes(1,2)@h[:t+1,i].swapaxes(0,1)
    b=np.column_stack([U,G.reshape(len(j),-1)])
    if check:
        hist,logits=state(w,v)
        active=hist[1:]>0
        terms=[]
        for enable in [True,False]:
            active[t,I,j]=enable
            wp,zp=state(w,v,active)
            pm=softmax(zp,axis=1);pm[I,y]-=1.
            terms.append(grad(w,v,wp,pm,active))
        q=terms[0]-terms[1]
        np.testing.assert_allclose(q[:,:b.shape[1]],jump[:,None]*b,atol=2e-10,rtol=2e-9)
        np.testing.assert_allclose(q[:,b.shape[1]:],0.,atol=2.e-10)
    return b,jump,weight
def surface(w,x,directions,p,verify=False,block=128):
    # Output ordered by timestep, direction, unit, metric.
    n,d=len(w.Wo),len(w.Wi)
    K=d+d*d
    h=field.states(w,x)[0]
    g=directions[:,:K]
    out=np.zeros((n,len(g),d,5))
    for t in range(n):
        for start in range(0,len(x),block):
            sl=slice(start,start+block)
            b,jump,f=section(w,x[sl],h[:,sl],t,check=verify and start==0)
            prob=np.abs(b@g.T)*f[:,None]
            energy=np.sum((b*p[:K])**2,1)
            euclidean=np.sum(b*b,1)
            # slope jump, b alignment, no downstream signal
            op=np.column_stack([np.ones(len(b)),jump**2,energy,energy*jump**2,euclidean*jump**2])
            out[t]+=np.einsum('mik,mir->kir',prob.reshape(-1,d,len(g)),op.reshape(-1,d,5))/len(x)
    return out
def direct(w,x,step,p,check=False):
    a,r,o=w
    d,n=len(a),len(o)
    e=field.unpack(field.pack(w)+step,d,n)
    h,z=state(w,x)
    f=h[1:]>0
    q=softmax(z,axis=1)
    H,Z=state(e,x)
    flip=(H[1:]>0)!=f
    P=softmax(Z,axis=1)
    y=x.argsort(axis=1,kind='stable')[:,-2]
    I=np.arange(len(x))
    P[I,y]-=1.;q[I,y]-=1.
    ga=grad(w,x,h,q)
    gb=grad(e,x,H,P)
    linear,zl=state(e,x,f)
    fixed=grad(e,x,linear,P,f)
    tg=grad(w,x,h,P)
    if check:
        np.testing.assert_allclose(ga,rows(w,x,y),atol=1e-12)
        np.testing.assert_allclose(gb,rows(e,x,y),atol=1e-12)
        same=~flip.any((0,2))
        np.testing.assert_allclose(gb[same],fixed[same],atol=1e-12)
    def met(g):return np.einsum('mi,mi->m',g*p,g*p)
    return np.column_stack([flip.sum((0,2)),flip.any((0,2)),met(gb-ga),met(gb-fixed),met(fixed-ga),met(tg-ga),met(fixed-tg),
       np.sum((gb-ga)**2,axis=1),np.sum((gb-fixed)**2,axis=1)])
def paneldev(s,size,time=4):
    z=np.load(outdir/f'test{s}_{size[0]}.npz')
    w=field.unpack(z['a'][time-1,0],*size)
    p=z['sc']
    d=z['a'][time-1,1]-z['a'][time-1,0]
    a,r,o=w
    alpha=np.random.default_rng(870973).standard_normal(len(a))
    gauge=field.pack([a*alpha,r*(alpha[:,None]-alpha),-o*alpha])
    g=gauge*np.linalg.norm(d)/np.linalg.norm(gauge)
    return w,p,np.stack([d,g])
def smoke():
    for size in sizes:
        d,n=size
        s=865000
        w,p,vec=paneldev(s,size)
        x=panel(n,870800,8)[0]
        v=surface(w,x,vec,p,True,32)
        assert np.max(v[:,1])<1.e-7
        assert (v[0]==0).all()
        print(size,v[:,0].sum((0,1)),'gauge',v[:,1].max(),flush=True)
        print('dose',direct(w,x,vec[0],p,True).mean(0))
def pilot(size,s=865000,k=15):
    tic=process_time()
    d,n=size
    w,p,v=paneldev(s,size)
    stats=surface(w,panel(n,870800,11)[0],v,p)
    print('expected crossing, jump power, no-costate, metric, plain',stats[:,0].sum((0,1)),'by token',stats[:,0,:,3].sum(1),process_time()-tic)
    data=panel(n,870810,k)[0]
    for alpha in [2.,1.,.25,.0625,.015625,.00390625]:
        z=np.concatenate([direct(w,u,v[0]*alpha,p) for u in np.array_split(data,len(data)//1024)])
        print('dose',alpha,'mean/dose',np.round(z.mean(0)/alpha,6),'CPU',process_time()-tic,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:
        for size in sizes[::-1]:pilot(size)
