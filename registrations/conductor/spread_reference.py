from disperse import *
from scipy.special import ndtr, ndtri
def opening(w,x):
    a,r,_=w
    h=np.zeros((len(x),len(a)))
    out=[]
    for column in x.T:
        u=h@r.T
        z=np.divide(u,abs(a),where=a!=0.,out=np.zeros_like(u))
        out.append(np.where(a==0.,u>0.,ndtr(z)))
        h=np.maximum(u+column[:,None]*a,0.)
    return np.stack(out)
def resample(w,v,x,p,rng,draws):
    q=opening(v,x)
    d=len(w.Wi)
    different=np.signbit(w.Wi)!=np.signbit(v.Wi)
    width=np.where(different,1-np.abs(p+q-1),abs(p-q))
    cdf=width.cumsum()
    if not cdf[-1]:return 0.,None
    ix=np.searchsorted(cdf,(np.arange(draws)+rng.uniform())*cdf[-1]/draws,side='right')
    i,j,k=np.unravel_index(ix,p.shape)
    flipped=different[k]
    u=p[i,j,k];z=q[i,j,k];m=width[i,j,k]
    coin=rng.random(draws)*m
    lo=np.minimum(u,1-z)
    raw=np.where(flipped,np.where(coin<lo,coin,1-(m-coin)),np.minimum(u,z)+coin)
    xx=x[j].copy()
    xx[np.arange(draws),i]=np.where(np.signbit(w.Wi[k]),1.,-1.)*ndtri(raw.clip(np.nextafter(0.,1.),np.nextafter(1.,0.)))
    return cdf[-1]/len(x),xx

def score(w,v,sc,H,x,p,rng,draws,check=False):
    c,xx=resample(w,v,x,p,rng,draws)
    if xx is None:return np.zeros(6)
    sums=np.zeros(5)
    for j in range(0,draws,1024):
        X=xx[j:j+1024]
        y=X.argsort(1,kind='stable')[:,-2]
        h,p1,mask=jumps.residuals(w,X,y)
        h2,p2,f=jumps.residuals(v,X,y)
        k=(mask!=f).sum((0,2))
        if np.any(k==0):raise ValueError((len(k),sum(k==0),'empty'))
        a=v,X,h2,p2
        d=jumps.rows(*a,f)-jumps.rows(*a,mask)
        b=(sc*sc)*d
        if check:
            np.testing.assert_allclose(gj.local(w,v,X,sc)[:,3],np.sum(d*b,1),atol=1e-10,rtol=1e-10)
        S=np.einsum('ij,ij->i',b,d);T=np.einsum('ij,ij->i',b,b@H)
        sums+=np.stack([S,T,np.ones_like(k),S*(k>1),T*(k>1)])@(1./k)
    return np.r_[c,c*sums/draws]
def matched(q,arms,sc,H,s,age,rows,draws,rep=0,check=False,z=(16,10)):
    rng=np.random.default_rng(s+51000000+age*10+rep*1000000)
    x=rng.standard_normal((rows,z[1]))
    w=field.unpack(q[0],*z)
    p=opening(w,x)
    out=[]
    for b in arms:
        v=field.unpack(b[0],*z)
        row=score(w,v,sc,H,x,p,rng,draws,check)
        if check:np.testing.assert_allclose(row[0],jumps.conditional_counts(w,v,x).sum(),atol=1e-12)
        out.append(row)
    return np.stack(out)
def test():
    tic=process_time()
    for s in (871001,871008,871032):
        for d,n in ((2,2),(4,3),(16,10)):
            z=(d,n)
            prior=dict(np.load(target(s,z,'prior')))
            a,b,sc,H=[prior[k] for k in ('a','b','sc','H')]
            out=matched(a,b[:1],sc,H,s,AGE,16384,8192,check=True,z=z)
            direct=np.load(target(s,z,'local'))['local'][0]
            print(s,z,'imp',out[0,:2],'iid/angle',direct[[0,3]],'mult frac',out[0,4]/out[0,1],process_time()-tic,flush=True)
    q=np.load(datafile(865000,(16,10)))['states'][ages.index(4096)]
    a,first,dt,sc,H,lam,U,Q,basis,mu,shape=prepare(q,865000,4096)
    pred=mean_law(mu,Q,lam)
    for j in range(2):
        X=matched(a,first,sc,H,865000,4096,8192,4096,j,True)
        print('pred and actual',j,np.column_stack([pred[:,0],X[:,:3],pred[:,0,1]/X[:,1]]),'cost',process_time()-tic)
def old(s,age):
    fn=spath/f'cond-{s}-{age}.npz'
    if fn.exists():return
    q=np.load(datafile(s,(16,10)))['states'][ages.index(age)]
    a,first,dt,sc,H,lam,U,Q,basis,mu,shape=prepare(q,s,age)
    pred=mean_law(mu,Q,lam)
    xx=matched(a,first,sc,H,s,age,8192,4096)
    save(fn,exact=xx,pred=pred[:,0],shape=shape)
def summaries(g,age):
    records=[dict(np.load(spath/f'cond-{s}-{age}.npz')) for s in g]
    p,y=[np.stack([v[k] for v in records])[:,:,:3] for k in ('pred','exact')]
    rel=lambda x:x[:,5::2,:].mean(0)/x[:,6::2,:].mean(0)
    a,b=p.mean(0),y.mean(0)
    print('age',age,'pred',np.round(rel(p),2),'measured',np.round(rel(y),2),'bias',np.round(a/b,2))
    print('mae/mean by comp.',np.round(abs(y-p).mean(0)/b,2))
if __name__=='__main__':
    if 'test' in sys.argv:test()
    else:
        n=int(sys.argv[1])
        tic=process_time()
        g=list(range(865000,865000+n))
        for age in ages0:
            for s in g:
                old(s,age)
                print('done',s,age,process_time()-tic,flush=True)
            summaries(g,age)
