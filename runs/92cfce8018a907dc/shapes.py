from adjoint import *

def axes(w,c,h=2.):
    n=c.n
    u=np.concatenate((np.zeros((1,7)),np.eye(7),-np.eye(7)))
    x=c.inputs(np.broadcast_to(u[None,:,:]*h,(n,15,7)))
    m=score(w,x.reshape(-1,10),np.repeat(c.y,15)).reshape(n,15)
    return m[:,0], (m[:,1:8]-m[:,8:])/(2*h),(m[:,1:8]+m[:,8:]-2*m[:,:1])/(2*h*h)

def polynomial(a,b,d,z,k=.5,terms=10):
    mu=a+d.sum(1)
    sd=np.sqrt(norm(b)**2+2*norm(d)**2)
    unit=np.maximum(np.maximum(sd,np.abs(mu)/4),1e-50)
    margin=a[:,None]+np.einsum('ij,ikj->ik',b,z)+np.einsum('ij,ikj->ik',d,z*z)
    mean=np.full_like(a,.5)
    approx=np.full_like(margin,.5)
    for j in 2*np.arange(terms)+1:
        t=j*np.pi/8
        v=t/unit
        w=2*np.exp(-.5*(k*t)**2)/(np.pi*j)
        p=1-2j*v[:,None]*d
        ch=np.exp(1j*v*a-.5*(((v[:,None]*b)**2/p)+np.log(p)).sum(1))
        mean+=w*ch.imag
        approx+=w*np.sin(v[:,None]*margin)
    return mean,approx-mean[:,None]

def check(w,c,z):
    for h in [1.,1.5,2.,2.5]:
        a,b,d=axes(w,c,h)
        yield 'linear'+str(h),linear(a+d.sum(1),b,z,.5)
        for k in [.35,.5,.75,1.]:
            yield f'quad{h}/{k}',polynomial(a,b,d,z,k)
if __name__=='__main__':
    from pilot import run
    run(768,32,check)

KNOTS = [-2.,-.5,0.,.5,1.,1.5,2.,2.5]


def breaks(w,c,knots):
    # The median anchor is shared by all seven sections.
    n=c.n
    off=[t for t in knots if t!=0]
    x=np.zeros((7,len(off),7))
    i=np.arange(7)
    x[i,:,i]=off
    u=np.concatenate([np.zeros((1,7)),x.reshape(-1,7)])
    v=c.inputs(np.broadcast_to(u,(n,*u.shape)))
    val=score(w,v.reshape(-1,10),np.repeat(c.y,len(u))).reshape(n,len(u))
    k=knots.index(0.)
    batch=val[:,1:].reshape(n,7,len(off))
    return np.concatenate([batch[:,:,:k],np.broadcast_to(val[:,:1,None],(n,7,1)),batch[:,:,k:]],2)


def spline(w,c,z,knots,k=.5,terms=10):
    val=breaks(w,c,knots)
    idx=knots.index(0.)
    a=val[:,0,idx].copy()
    val-=a[:,None,None]
    # Linear interpolation in U=Phi(z), flat tails beyond extreme knots.
    val=val[:,:,[0,*range(len(knots)),-1]]
    U=np.r_[0.,F(knots),1.]
    L=val[:,:,:-1]
    width=np.diff(U)
    delta=np.diff(val,axis=-1)
    mid=L+.5*delta
    m=(mid*width).sum(2)
    var=((mid**2+delta**2/12)*width).sum(2)-m**2
    mu=a+m.sum(1)
    unit=np.maximum.reduce([np.sqrt(np.maximum(0,var.sum(1))),np.abs(mu)/4,np.full(len(a),1e-50)])
    v=F(z)
    j=np.searchsorted(U,v,side='right')-1
    key=(c.i[:,None,None],np.arange(7),j)
    margin=a[:,None]+(L[key]+delta[key]*(v-U[j])/width[j]).sum(2)
    mean=np.full_like(a,.5)
    H=np.full_like(margin,.5)
    for j in 2*np.arange(terms)+1:
        t=j*np.pi/8
        u=t/unit
        w=2*np.exp(-.5*(k*t)**2)/(np.pi*j)
        p=u[:,None,None]
        ch=np.exp(1j*u*a)*np.prod((width*np.exp(1j*p*mid)*np.sinc(p*delta/(2*np.pi))).sum(2),axis=1)
        mean+=w*ch.imag
        H+=w*np.sin(u[:,None]*margin)
    return mean,H-mean[:,None]
