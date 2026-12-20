"""What is the most ANY function of the chosen direction can explain?"""
import sys
import csv
from time import process_time,perf_counter
from study import stats
from control import *
from rank import mapped,rank_anchors

def unit(b):
    r=np.sqrt((b*b).sum(-1,keepdims=True))
    return np.divide(b,r,out=np.zeros_like(b),where=r>0)


def fix(z,e,*dirs):
    """Conditional iid copy given the projections along the supplied orthonormal basis."""
    out=e
    for u in dirs:
        if u.ndim==2:
            u=u[:,None,:]
        out=out+np.einsum('ijk,ijk->ij',z-e,u)[:,:,None]*u
    return out


def residualize(b,u):
    v=unit(b)
    r=v-np.sum(v*u,axis=1)[:,None]*u
    # Ignore a numerically collinear second direction.
    r[norm(r)<1e-10]=0.
    return unit(r)


def logits(w,x,mask=None):
    wi,R,O=unpack(w)
    h=np.zeros((*x.shape[:-1],16))
    for t in range(10):
        u=h@R.T+x[:,:,t,None]*wi
        h=np.maximum(0.,u) if mask is None else mask[:,None,t,:]*u
    return h@O.T


def second(w,c,mask,r):
    wi,R,O=unpack(w)
    x=c.assemble(np.broadcast_to(Q(c.p[:,None]*.5),(c.n,7)))
    L=logits(w,x[:,None])[:,0]
    y=L[c.i,c.y]
    L[c.i,c.y]=L[c.i,r]=-np.inf
    s=L.argmax(1)
    a=y-L[c.i,s]
    g=O[c.y]-O[s]
    J=np.empty_like(x)
    for t in range(9,-1,-1):
        g*=mask[:,t]
        J[:,t]=g@wi
        g=g@R
    b=J[c.i[:,None],c.free]*(c.p*np.exp(.5*Q(.5*c.p)**2))[:,None]
    return a,b


def bvn(x,y,rho):
    # Plackett identity, r=sin(theta). At k=.5, |rho|<=.8.
    g,w=np.polynomial.legendre.leggauss(24)
    theta=np.arcsin(rho)
    t=theta[:,None]*(g+1.)*.5
    f=x[:,None]; h=y[:,None]
    arg=-((f-np.sin(t)*h)**2/np.cos(t)**2+h*h)*.5
    return F(x)*F(y)+theta/(4*np.pi)*(np.exp(arg)@w)


def joint(a,b,f,g,z,k=.5):
    s1,s2=np.maximum(norm(b),1e-100),np.maximum(norm(g),1e-100)
    q=np.hypot(1.,k)
    mu=bvn(a/(s1*q),f/(s2*q),np.sum(b*g,axis=1)/(s1*s2*q*q))
    h=probit(a[:,None]+np.einsum('ij,ikj->ik',b,z),k*s1[:,None])
    h*=probit(f[:,None]+np.einsum('ij,ikj->ik',g,z),k*s2[:,None])
    return mu,h-mu[:,None]


def sign_copy(w,c,z,e):
    p=np.minimum(.5/c.p,1.)
    u=F(z[:,:,0])
    g=(u>=p[:,None]).astype(int)
    # Width and direction of the realized component.
    lo=g*p[:,None]
    width=np.where(g,1.-p[:,None],p[:,None])
    left=anchor(w,c,(0,p))[1]
    right=anchor(w,c,(np.where(p<1,p,0),1))[1]
    d=np.where(g[:,:,None],unit(right)[:,None,:],unit(left)[:,None,:])
    zz=z.copy()
    zz[:,:,0]=Q((u-lo)/width)
    proj=fix(zz,e,d)
    for name,v in [('sign',e.copy()),('signA',proj)]:
        v[:,:,0]=Q(lo+width*F(v[:,:,0]))
        yield name,v


def rank_copy(w,c,z,e,bins=4):
    branch,zz=mapped(c,z,bins)
    a,beta=rank_anchors(w,c,bins)
    selected=beta[c.i[:,None],branch]
    proj=fix(zz,e,unit(selected))
    i,j=np.indices(branch.shape)
    k=branch%7
    raw=F(z)
    for name,v in [('group',e),('groupA',proj),('fourth',None)]:
        if v is None:
            f=raw.max(2)
            u=f[:,:,None]*F(e)
        else:
            f=((branch//7+F(v[i,j,k]))/bins)**(1./7)
            u=f[:,:,None]*F(v)
        u[i,j,k]=f
        yield name,Q(u)


def trial(w,c,z,e):
    x=c.inputs(z)
    pred,true=panel(w,x)
    assert np.all(true==c.y[:,None])
    y=(pred==true).astype(float)
    out={}
    def loss(key,new):
        assert np.isfinite(new).all()
        alt,labels=panel(w,c.inputs(new))
        assert np.array_equal(labels,true)
        out[key]=np.mean(y!=(alt==labels))*.5

    a,b,r,mask=anchor(w,c)
    f,g=second(w,c,mask,r)
    u=unit(b)
    _,ax,_=axes(w,c)
    loss('fresh',e)
    loss('A',fix(z,e,u))
    loss('roll',fix(z,e,np.roll(u,1,axis=1)))
    loss('axes',fix(z,e,unit(ax)))
    loss('two',fix(z,e,u,residualize(g,u)))
    loss('Aaxes',fix(z,e,u,residualize(ax,u)))
    for name,v in sign_copy(w,c,z,e):
        loss(name,v)
    for name,v in rank_copy(w,c,z,e):
        loss(name,v)
    for name,(m,d) in [('A',linear(a,b,z,.5)),('joint',joint(a,b,f,g,z))]:
        q=stats(y,m,d)
        for key,j in [('v',2),('var',3),('cov',4),('cmse',6),('center',9)]:
            out[name+'_'+key]=q[j]
    # Gate/rival factorial audit. Unfrozen methods here consume actual activations.
    Z=a[:,None]+np.einsum('ij,ikj->ik',b,z)>0.
    L=logits(w,x)
    G=logits(w,x,mask)
    assert np.array_equal(L.argmax(2),pred)
    ii=c.i[:,None],np.arange(z.shape[1])
    def fixed(H):
        return H[*ii,c.y[:,None]]>H[*ii,r[:,None]]
    out['switch']=np.mean((~fixed(L))!=(~fixed(G)))
    out['rivalmiss']=np.mean(fixed(L)!=y)
    native_fixed=fixed(L)
    L[*ii,c.y[:,None]]=-np.inf
    out['rivalchange']=np.mean(L.argmax(2)!=r[:,None])
    for key,m in [('z',Z),('x',fixed(G)),('g',native_fixed),('r',G.argmax(2)==c.y[:,None])]:
        out['err_'+key]=np.mean(m!=y)
        out['cond_'+key]=(m-y).var(axis=1,ddof=1).mean()
    out['wrong_inside']=np.mean((Z!=y)&(c.v[:,2,None]>0))
    out['bias']=np.mean(Z-y)
    return out


def main(where,pilot=False,quick=False):
    t=perf_counter(); start=process_time()
    jobs=list(cases())
    if pilot:
        jobs=[(b,4,2) for b in range(6)]
    elif quick:
        jobs=[(0,0,1),(0,0,2),(2,J,0),(5,7,2)]
    p=DIR/where/('auditpilot.tsv' if pilot else 'projection.tsv')
    with p.open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        for i,(b,j,s) in enumerate(jobs):
            r=rng([(5610090 if pilot else 5616000)+b,j])
            w=weights(b,j,SCALES[s],pilot)
            c=contexts(r.standard_normal((1024,10)))
            z,e=r.standard_normal((2,c.n,16,7))
            row=trial(w,c,z,e)
            if not i:
                writer.writerow(['b','j','s',*row])
            writer.writerow([b,j,s,*row.values()])
            if i%20==0 or i+1==len(jobs):
                print('projection',i+1,'of',len(jobs),'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)
    print(hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]=='pilot',sys.argv[2]=='quick')
