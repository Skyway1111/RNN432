"""Pilot-only alternatives."""
from adjoint import *
from pilot import run

def rivals(w,c,z,k=0.5,mult=1):
    # Combine exact-centred probits with margin gap-dependent mixing.
    n = c.n
    a,b,r,_ = anchor(w,c)
    u,R,O = unpack(w)
    low = np.broadcast_to(Q(c.p*.5)[:,None], (n,7))
    x = c.assemble(low)
    h = np.maximum(x[:,0,None]*u,0.)
    route=[h>0]
    for t in range(1,10):
        h=np.maximum(h@R.T+x[:,t,None]*u,0.)
        route.append(h>0)
    l=h@O.T
    l[c.i,c.y]=-np.inf
    m = np.zeros(n)
    d = np.zeros(z.shape[:2])
    p = np.zeros(n)
    for i in range(mult):
        j=l.argmax(1)
        aj=(h*O[c.y]).sum(1)-l[c.i,j]
        l[c.i,j]=-np.inf
        g=O[c.y]-O[j]
        J=np.empty_like(x)
        for t in range(9,-1,-1):
            g*=route[t]
            J[:,t]=g@u
            g=g@R
        bj=J[c.i[:,None],c.free]*(c.p[:,None]*np.exp(.5*low**2))
        mi,di=linear(aj,bj,z,k)
        wt=(1.-mi)+.00001
        m+=mi*wt
        d+=di*wt[:,None]
        p+=wt
        yield 'mix'+str(i+1),(m/p,d/p[:,None])

def secants(w,c,z):
    n=c.n
    a,b,r,_=anchor(w,c)
    e=np.eye(7)[np.argmax(abs(b),1)]
    for tag,u in (('all',np.ones_like(b)/np.sqrt(7)),('max',e),('adj',b/np.maximum(norm(b),1e-50)[:,None])):
        for step in [1.,2.]:
            lo,hi=[score(w,c.assemble(Q(c.p[:,None]*F(s*u))),c.y) for s in (-step,step)]
            d=((hi-lo)/2/step)[:,None]*u
            yield tag+str(step),linear((hi+lo)/2,d,z,.5)
    for step in [.5,1.,1.5,2.]:
        x = c.inputs(np.broadcast_to(np.r_[np.eye(7),-np.eye(7)][None,:,:]*step,(n,14,7)))
        m = score(w,x.reshape(-1,10),np.repeat(c.y,14)).reshape(n,2,7)
        bsec = (m[:,0]-m[:,1])/(2*step)
        yield f'sec{step}',linear(a,bsec,z,.5)
        # centered second moment corrections
        mean = a+(m.mean(1)-a[:,None]).sum(1)/step**2
        yield f'secm{step}',linear(mean,bsec,z,.5)
    yield from rivals(w,c,z,.5,3)

def hinge(w,c,z,k,mean):
    n=c.n
    u,R,O=unpack(w)
    h=np.zeros((n,16))
    G=[]
    beta=[]
    q=np.broadcast_to(Q(c.p[:,None]*.5),(n,7))
    x=c.assemble(q)
    pos=np.full((n,10),-1)
    pos[c.i[:,None],c.free]=np.arange(7)
    low=c.lower(z)
    d=np.zeros(z.shape[:2])
    imp=[]
    for t in range(10):
        v=h@R.T
        h = np.maximum(v+u*x[:,t,None],0.)
        g = (h>0).astype(float)
        i=np.where(pos[:,t]>=0)[0]
        if len(i):
            cut=np.minimum(-v[i]/u,c.v[i,-1,None])
            f=F(cut)/c.p[i,None]
            active=np.where(u<0,f,1-f)
            phi=lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)
            ex=np.where(u<0,-phi(cut),phi(cut)-phi(c.v[i,-1,None]))/c.p[i,None]
            hm=active*v[i]+u*ex
            if mean:
                g[i]=active
                h[i]=hm
            imp.append((i,v[i],hm))
        G.append(g)
    l=h@O.T
    a=l[c.i,c.y]
    l[c.i,c.y]=-np.inf
    r=l.argmax(1)
    a=a-l[c.i,r]
    g=O[c.y]-O[r]
    for t in range(9,-1,-1):
        if (pos[:,t]>=0).any():
            i,v,hm=imp.pop()
            xx=low[i,:,pos[i,t].astype(int)]
            hh=np.maximum(v[:,None,:]+u*xx[:,:,None],0.)
            d[i]+=np.einsum('ijk,ik->ij',hh-hm[:,None,:],g[i])
        g=(g*G[t])@R
    # Do not score standardization using the sample SD. Here only diagnose raw directions.
    return a,d

def alternatives(w,c,z):
    for t,q in secants(w,c,z):
        yield t,q
    for m in [False,True]:
        a,d=hinge(w,c,z,.5,m)
        for s in [1,5,10]:
            yield f'hinge{m}{s}',(probit(a,s), d*np.exp(-.5*(a/s)**2)[:,None]/(s*np.sqrt(2*np.pi)))
    for bins in [1,2,4]:
        for k in [.5,1]:
            yield f'r{bins}/{k}',fourth(w,c,z,k,bins)
if __name__=='__main__':
    run(512,32,alternatives)
