from native_batch import *
from impulse_modes import root2, moments
from scipy.linalg import solve_discrete_lyapunov

def analytic(a,c=1.):
    # y = projected mean gradient, u = momentum, discretized with coefficient a=λ η
    U=c/(19-.5*a)
    G=9.5*a*U
    GU=-.5*a*U
    return U,G,GU
def lyap(a,c):
    M=np.array([[1-.1*a,-.9*a],[.1,.9]])
    b=np.array([-.1*a,.1])
    W=solve_discrete_lyapunov(M,c*np.outer(b,b))
    np.testing.assert_allclose(analytic(a,c),(W[1,1],W[0,0],W[0,1]),rtol=2e-11,atol=1e-16)
    return W

@cache
def panel(n,seed,k):
    x=ndtri(qmc.Sobol(n,scramble=True,seed=seed+n).random_base2(k))
    return x,x.argsort(1)[:,-2]
def rows(w,x,y):
    h,adj=field.states(w,x)
    adj[np.arange(len(y)),y]-=1
    dh=field.backward(w,h,adj)
    da=np.einsum('mti,mt->mi',dh,x)
    dr=dh.swapaxes(1,2)@h[:-1].swapaxes(0,1)
    do=adj[:,:,None]*h[-1][:,None,:]
    return np.concatenate((da,dr.reshape(len(y),-1),do.reshape(len(y),-1)),1)
def stats(w,panel,s,Q):
    x,y=panel
    m2=0.;m1=0.
    for i in range(0,len(x),2048):
        z=rows(w,x[i:i+2048],y[i:i+2048])
        f=(z*s)@Q
        m1+=f.sum(0);m2+=np.einsum('mi,mi->i',f,f)
    g=m1/len(x)
    return g,(m2/len(x)-g*g).clip(0)/1024
def estimate(s,size,j):
    d,n=size
    age=ages[j]
    p,m,v=np.load(datafile(s,size))['states'][j]
    w=field.unpack(p,d,n)
    x=panel(n,865985,12)[0]
    lam,Q,sc=moments(s,size,j,x)
    g1=(np.load(datafile(s,size,'forecast'))['grad'][j]*sc)@Q
    g2,c=stats(w,panel(n,866800,14),sc,Q)
    mom=(m*sc)@Q
    eta=response.rates(d,age-1,1)[0]
    return np.stack([eta*np.maximum(lam,0.),mom,g1,g2,c,lam/1024])
def collect(s,size):
    f=root2/f'stationary_{s}_{size[0]}.npz'
    if not f.exists():
        z=np.stack([estimate(s,size,j) for j in range(len(ages))])
        assert np.isfinite(z).all()
        save(f,arr=z)
def check():
    for a in np.geomspace(1e-5,37.5,50):lyap(a,.03)
    print('Lyapunov identities passed')
    for size in sizes:
        d,n=size
        row=np.load(datafile(865000,size))['states'][0,0]
        w=field.unpack(row,d,n)
        x,y=panel(n,866800,8)
        r=rows(w,x,y)
        np.testing.assert_allclose(r.mean(0),natural_gradient(w,x),atol=1e-13)
        p,q=response.jacobian(w,x)
        p[np.arange(len(y)),y]-=1
        np.testing.assert_allclose(r,np.einsum('bn,bnf->bf',p,q),atol=1e-12)
        print('rows match',size)
def analyze(z,alpha=(.001,.01,.1,1,5,10)):
    a,u,g,h,c,t=z.transpose(2,0,1,3)
    gmean=(g+h)/2
    U,G,GU=analytic(a,c)
    F,Fg,Fgu=analytic(a,t)
    assert a.max()<38
    stats={}
    for i,(l,r) in enumerate(zip((0,*alpha),(*alpha,38))):
        mask=(a>=l)&(a<r)
        m=lambda x:(x*mask).sum((1,2)).mean()
        if m(1)==0:continue
        total=m(a)
        stats[i]=np.array([l,r,m(1),total/m(1),m(u*u)/m(U),m(g*h)/m(G),m(u*gmean)/m(GU),
              m(c)/m(t),m(u*u)/m(F),m(g*h)/m(Fg),m(gmean*u)/np.sqrt(m(u*u)*max(1e-30,m(g*h))),
              m(GU)/np.sqrt(m(G)*m(U)),m(.25*a*a*u*u+a*u*gmean)/max(1e-30,m(g*h)),m(a*u*u)/m(U*a)])
    return stats
def load(group,size):
    return np.stack([np.load(root2/f'stationary_{s}_{size[0]}.npz')['arr'] for s in group])
def report(group,size):
    data=load(group,size)
    print(size,group,'max',data[:,:,0].max())
    for j,age in enumerate(ages):
        print(age,'bounds, count, mean a, U/G/GU actual to prediction, c/Fisher, u,g ratios vs fisher, measured cos, predicted, relative ΔMSE vs zero, U weighted')
        v=analyze(data[:,j:j+1])
        for q in v.values():print(*np.round(q,4))
if __name__=='__main__':
    if sys.argv[1]=='smoke':check()
    elif sys.argv[1] in ('dev','all'):
        tic=process_time()
        for size in sizes[::-1]:
            for s in (cohort[:8] if sys.argv[1]=='dev' else cohort):
                collect(s,size);print(size,s,'cpu',process_time()-tic,flush=True)
    else:
        for size in sizes[::-1]: report(cohort[:8] if sys.argv[1]=='show' else cohort,size)
