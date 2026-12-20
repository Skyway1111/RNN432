"""Exact mixtures over the two largest of the seven truncated inputs."""
from adjoint import *

def mapped(c,z,bins=1,depth=1):
    # z -> (identity of ranks, bin, fresh independent normals).
    u=F(z)
    j=u.argmax(2)
    f=u.max(2)
    b=np.minimum((bins*f**7).astype(int),bins-1)
    i,r=np.indices(j.shape)
    v=u/f[:,:,None]
    if depth==2:
        v[i,r,j]=0
        m=v.argmax(2)
        g=v.max(2)
        v/=g[:,:,None]
        v[i,r,m]=g**6
        group=(b*7+j)*6+(m-(m>j))
    else:
        group=b*7+j
    v[i,r,j]=bins*f**7-b
    return group,Q(v)


def rank_anchors(w,c,bins=1,depth=1):
    n=c.n
    gcount=7*bins*(6 if depth==2 else 1)
    a,beta=np.empty((n,gcount)),np.empty((n,gcount,7))
    for g in range(gcount):
        k,t=divmod(g,6) if depth==2 else (g,None)
        b,j=divmod(k,7)
        u4=((b+.5)/bins)**(1/7)
        p=c.p
        f=p*u4
        r5=.5**(1/6)
        f5=f*r5 if depth==2 else f
        u=np.broadcast_to(f5[:,None]*.5,(n,7)).copy()
        u[:,j]=f
        if depth==2:
            t+=t>=j
            u[:,t]=f5
        low=Q(u)
        a[:,g],J,_,_=score(w,c.assemble(low),c.y,True)
        # Derivative wrt fractions after canceling phi(0).
        jac=J[c.i[:,None],c.free]*np.exp(.5*low**2)
        beta[:,g,:]=jac*f5[:,None]
        beta[:,g,j]=np.sum(jac*u,axis=1)/(7*(b+.5))
        if depth==2:
            jac[:,j]=0.
            beta[:,g,t]=np.sum(jac*u,axis=1)/3
    return a,beta


def ranks(w,c,z,k=.5,bins=1,depth=1):
    group,v=mapped(c,z,bins,depth)
    a,beta=rank_anchors(w,c,bins,depth)
    r=np.sqrt((beta**2).sum(2))
    m=probit(a,r*np.hypot(1.,k))
    mean=m.mean(1)
    ii=(c.i[:,None],group)
    d=np.einsum('ijk,ijk->ij',beta[ii],v)
    h=probit(a[ii]+d,k*r[ii])
    yield 'all',(mean,h-mean[:,None])
    yield 'branch',(mean,m[ii]-mean[:,None])
    yield 'inside',(np.zeros(c.n),h-m[ii])
    p=probit(a,1.)
    yield 'simple',(p.mean(1),p[ii]-p.mean(1)[:,None])

def test(w,c,z):
    for bins,depth in [(1,1),(4,1),(1,2),(2,2)]:
        for tag,q in ranks(w,c,z,.5,bins,depth):
            yield f'r{bins}d{depth}{tag}',q

if __name__=='__main__':
    from pilot import run
    run(512,32,test)
