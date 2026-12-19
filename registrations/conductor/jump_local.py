from jump_trial import *
from numpy.polynomial.legendre import leggauss
def integrate2(w,v,p,order=48,rays=64):
    # sign x1 and angle atan(x2 / |x1|), Rayleigh radius
    def root(q,sigma):
        a,r,o=q
        return np.arctan(-(r@np.maximum(a*sigma,0))/a)
    phi,g=leggauss(order)
    length,lw=leggauss(rays)
    rho=(length+1)*5
    rw=5*lw*rho*np.exp(-rho**2/2)
    np.testing.assert_allclose(rw.sum(),1.,atol=1e-11,rtol=1e-11)
    out=0.
    for sigma in (-1,1):
        edges=np.unique(np.r_[-np.pi/2,np.pi/2,sigma*np.pi/4,root(w,sigma),root(v,sigma)])
        # also split at both decision boundaries to resolve narrow smooth responses
        extra=[]
        for net in (w,v):
            a,r,o=net
            c=r@np.maximum(a*sigma,0)
            slopes=(a*np.tan(.5*(edges[1:]+edges[:-1]))[:,None]+c)>0
            den=slopes@(a*(o[1]-o[0]))
            root_angle=np.arctan(np.divide(-(slopes@(c*(o[1]-o[0]))),den,out=np.zeros_like(den),where=den!=0))
            extra.extend(root_angle[(root_angle>edges[:-1])&(root_angle<edges[1:])&(den!=0)])
        edges=np.unique(np.r_[edges,extra])
        mid=.5*(edges[1:]+edges[:-1])
        half=np.diff(edges)/2
        theta=(mid[:,None]+half[:,None]*phi).ravel()
        wt=(half[:,None]*g).ravel()/(2*np.pi)
        raysx=np.column_stack([sigma*np.cos(theta),np.sin(theta)])
        x=(raysx[:,None]*rho[None,:,None]).reshape(-1,2)
        m=(wt[:,None]*rw).ravel()
        out+=m@local(w,v,x,p)
    return out
def local(w,v,x,p):
    xy=x,x.argsort(1,kind='stable')[:,-2]
    H,P,F=forward(w,xy)
    h,z,f=forward(v,xy)
    num=(f!=F).sum((0,2))
    delta=grad(v,x,h,z,f)-grad(w,x,H,P,F)
    j=np.zeros_like(delta)
    a=np.flatnonzero(num)
    if len(a):
        j[a]=grad(v,x[a],h[:,a],z[a],f[:,a])-grad(v,x[a],h[:,a],z[a],F[:,a])
    def norm(x):return np.einsum('mi,mi->m',x,x)
    return np.column_stack([num,num>0,norm(p*delta),norm(p*j),norm(p*(delta-j)),
                            norm(j),norm(p*j)*(num==1),norm(p*j)*(num>1)])
def law(s,z,q,orders=(16,18),k=3):
    a,b,eta=start(q,z,s)
    p=response.scale(q[2],AGE)
    w=field.unpack(a[0],*z)
    step=b[0,0]-a[0]
    d,n=z
    if n>2:
        x=np.random.default_rng(s+8000000).standard_normal((2**orders[int(n==3)],n))
    out=[]
    for u in doses[:k]:
        v=field.unpack(a[0]+u*step,*z)
        if n==2:row=integrate2(w,v,p)
        else:row=sum(local(w,v,X,p).sum(0) for X in np.split(x,len(x)//1024))/len(x)
        out.append(row)
    return np.stack(out)
def report_local(g,z):
    a=np.stack([np.load(target(s,z,'locdev'))['data'] for s in g])
    b=np.stack([np.load(target(s,z,'dev'))['v'][:,0].sum((0,1)) for s in g])
    print(z,'forecast',b.mean(0))
    for j,u in enumerate(doses[:a.shape[1]]):
        Q=a[:,j].mean(0)
        print(u,Q,'rho',Q[[0,3,5]]/(b.mean(0)[[0,3,4]]*u))
    print('per case',np.column_stack([b[:,3],a[:,0,3],a[:,0,4]]).round(6))
if __name__=='__main__':
    g=range(865000,865000+int(sys.argv[2]))
    for z in sizes[::-1]:
        for s in g:
            path=target(s,z,'locdev')
            if not path.exists():
                tic=process_time();q=old(s,z)
                a=law(s,z,q)
                if z[0]==2:
                    w,v,_=start(q,z,s)
                    val=integrate2(field.unpack(w[0],*z),field.unpack(v[0,0],*z),response.scale(q[2],AGE),24,96)
                    print('error',np.max(abs(val-a[0])))
                save(path,data=a)
                print('local',s,z,process_time()-tic,flush=True)
        report_local(g,z)
