"""Pre-batch forecasts. No intervention data are drawn in this module."""
from time import thread_time
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from design import Boundary, atom_flux, draw_normals, finite, folded_covariance, improve, shield, transport
from engine import prefix, flux
from law import PAIRS, EYE, stats, grid, forecast, adjoint, folded, orient

N, H = 128,32
ARMS = 'N A I P B K C L X Y W G F H D R T M V CF'.split()
CORE = ARMS[:8]
LOCAL = 'N J A C L CF B P T'.split()
RIVALS = 'base tangent smooth static GN Fisher nofeedback count'.split()
LOCAL_N = 12
PANELS = 4
INDEPENDENT = CORE+['avg']


def stream(base,i,t,j=0,r=0,dev=False):
    return np.random.default_rng([base+10000*dev,i,t,j,r])


def binary(q,cov):
    """Same four starts and passes for both extrema and covariance choices."""
    K=q[:,:,None]*cov*q[:,None]
    dominant=np.linalg.eigh(K)[1][:,:,-1]
    choices=np.stack([np.ones_like(q),orient(q),orient(dominant),orient(K.sum(2))]).astype(np.int8)
    both=[]
    for k in [-1,1]:
        d=improve(np.zeros((len(q)*4,32)),np.tile(K*k,(4,1,1)),choices.reshape(-1,32)).reshape(choices.shape)
        val=np.einsum('rti,tij,rtj->rt',d,K,d)
        both.append(d[(k*val).argmin(0),np.arange(len(q))])
    return both


def match_trace(F,K,d,rng):
    cost=(F.swapaxes(-1,-2)@F)*K
    def energy(s):
        return np.einsum('ti,tij,tj->',s,cost,s)
    e=energy(d)
    ix=np.array([np.concatenate([rng.permutation(np.arange(a,b)) for a,b in ((0,4),(4,20),(20,32))])
                 for _ in range(32)])
    candidates=d.T[ix].transpose(0,2,1)
    scores=np.array([energy(c) for c in candidates])
    return candidates[abs(scores-e).argmin()]


def table(raw,pair):
    """Indices 0..9 are D,U,V,target dead,target ray,signed ray,third true,Δaccuracy,accuracy,any dead."""
    a,b=PAIRS[pair]
    p=raw.sum(-3)
    U=p[...,a,b]+p[...,b,a]
    D=p[...,b,a]-p[...,a,b]
    v=p.sum(-3)
    c=3-a-b
    other=v[...,a,c]+v[...,b,c]+v[...,c,a]+v[...,c,b]
    third=raw[...,3-a-b,a,b]+raw[...,3-a-b,b,a]
    am=np.einsum('...tyyk->...',raw)
    ap=np.einsum('...tyky->...',raw)
    return np.stack([D.sum(-1),U.sum(-1),other,U[...,1],U[...,2:].sum(-1),
                     D[...,2:].sum(-1),third.sum(-1),ap-am,.5*(am+ap),p[...,1,:,:].sum((-2,-1))],-1)


def one_step(s,L,pair,first,perm,noise):
    U=Boundary(L.w[0])
    F=np.diag(-.1*L.A[0]+.002*L.mu[0]*L.B[0])
    q=U.G[pair]@F
    J=orient(q)
    hi,lo=binary(q[None],L.C[:1])
    g,_=binary(q[None],s.gn[None])
    rules=np.array([np.ones(32),2*J,first,hi[0],lo[0],g[0],2*np.ones(32),2*J[perm],
                    2*orient(s.strip[pair]@F)],np.int8)
    assert len(rules)==len(LOCAL)
    def model(c):
        # Gaussian batch contrasts for fixed signs, folded Gaussian for sorted signs.
        A=U.J@F
        z=draw_normals(c,noise)
        sd=np.sqrt(2/np.pi*np.diag(c))
        results=[]
        for code in rules:
            b=A*np.sign(code)
            if abs(code[0])==1:
                magnitude=np.sqrt(2/np.pi*np.maximum(0,((b@c)*b).sum(1)))
                signed=0.
            else:
                magnitude=np.abs(b@abs(z).T).mean(1)
                signed=(U.G[pair]@F)@(sd*np.sign(code))
            mass=(magnitude*U.p)@np.eye(3)[U.i]
            results.append([signed,mass[pair],mass.sum()-mass[pair]])
        return np.asarray(results)
    cov=2*L.C[0]
    # Retain measured variances when substituting Gauss-Newton correlations.
    f=np.sqrt(cov.diagonal()/np.maximum(s.gn.diagonal(),1.e-30))
    gn=s.gn*f*f[:,None]
    return rules,np.stack([model(cov),model(np.diag(cov.diagonal())),model(gn)])


def predict(state,i,t,dev=False):
    timers=[]
    tick=thread_time()
    def mark():
        nonlocal tick
        timers.append(thread_time()-tick)
        tick=thread_time()

    def panel(w,k):
        return stats(w,grid(stream(2223000,i,t,k,0,dev),12),1024)
    pair=i%3
    s=panel(state[0],0)
    U0=Boundary(state[0])
    current=U0.G[pair]
    mark()
    L=forecast(state,t,N+H,lambda w,k: panel(w,k) if k else s)
    F=adjoint(L,EYE)
    w=L.w[-1]
    U=Boundary(w)
    G=U.G[pair].copy()
    pre=transport(F[:N],L.C[:N])
    rec=transport(F[N:],L.C[N:])
    center=.5*pre+rec
    total=pre+rec
    mark()
    rng=stream(2223000,i,t,501,0,dev)
    noise=ndtri(qmc.Sobol(64,seed=rng).random_base2(5))
    noise=np.concatenate([noise,-noise])
    atom=atom_flux(w,total)[pair]
    smooth=np.stack([flux(w+shift)[pair] for shift in draw_normals(total,noise[:8])]).mean(0)
    target=smooth+atom
    Q=target@F[:N]
    d=orient(Q)
    gain=folded(L)[:N]
    K=folded_covariance(L.C[:N])
    mark()
    # Frozen-center controls get four times the design rows of a single block.
    alt=stats(state[0],grid(stream(2223000,i,t,502,0,dev),14),4096)
    def fixed(mode):
        base=forecast(state,t,N+H,lambda w,k:alt,N+H,mode=mode,freeze=True)
        return adjoint(base,current)[:N],folded(base)[:N]
    (gn,s0),(fi,_),(fr,_),(dg,_)=[fixed(mode) for mode in ('gn','fisher','full','diag')]
    ridge=-np.linalg.solve(np.diag(1/L.A[0])+(N/2+H)*alt.gn,current)
    mark()
    # Preserve sign counts in each matrix and the waveform of every routed site.
    perm=match_trace(F[:N],K,d,rng)
    U.G[pair]=target
    guarded=shield(F[:N],U,gain,pair)
    high,low=binary(Q,L.C[:N])
    pred_fisher,_=binary(Q,alt.gn)
    a=abs(Q)*gain
    site=4+(a*(a.sum(1,keepdims=True)-a)).sum(0)[4:].argmax()
    energy=np.sqrt(np.sum((L.A[:N]*gain)**2,0))
    others=np.arange(4,20) if site<20 else np.arange(20,32)
    others=others[others!=site]
    sham=others[np.argmin(abs(energy[others]-energy[site]))]
    X=d.copy();X[:,site]*=-1
    Y=d.copy();Y[:,sham]*=-1
    strip=panel(w,N+H).strip[pair]
    def fill(sign):
        return np.broadcast_to(sign,d.shape)
    rules=np.stack([fill(1),2*d,2*fill(orient(-current)),2*perm,2*fill(1),2*guarded,
                    high,low,2*X,2*Y,2*orient(G@F[:N]),2*orient(gn),2*orient(fi),
                    2*orient(fr),2*orient(dg),2*fill(orient(ridge)),2*orient(strip@F[:N]),
                    2*fill(d[N//2]),2*fill(orient(-alt.simple[pair])),pred_fisher]).astype(np.int8)
    assert len(rules)==len(ARMS)
    mark()
    # Cumulative variance on active surfaces and the predicted independent replica excess.
    contrast=K*d[:,:,None]*d[:,None,:]
    residual=transport(F[:N],contrast-(gain*d)[:,:,None]*(gain*d)[:,None,:])
    T=np.stack([transport(F[:N],(2*L.C[:N] if abs(r[0,0])==1 else K)*
                          np.sign(r)[:,:,None]*np.sign(r)[:,None,:]) for r in rules])
    indep=.5*T+pre+2*rec
    var=np.stack([target@T@target,np.trace(T,axis1=1,axis2=2),target@indep@target,
                  np.trace(indep,axis1=1,axis2=2)],-1)
    mass=np.stack([U.masses(T),U.masses(indep)])
    ordinary=2*total
    pop=np.stack([table(finite(w,center,T[1],np.zeros(32),noise),pair),
                  table(finite(w,np.zeros_like(center),indep[1],np.zeros(32),noise),pair),
                  table(finite(w,np.zeros_like(center),ordinary,np.zeros(32),noise),pair)])
    mark()
    coins=np.stack([stream(2224000,i,t,j,0,dev).choice(np.array([-1,1],np.int8),N) for j in range(PANELS)])
    # Conditional mean displacement for the assigned coin path, without seeing either batch.
    delta=np.einsum('tij,tj,rt->ri',F[:N],gain*d,coins)
    cond=np.stack([table(finite(w,center,residual,v,noise),pair) for v in delta])
    forecasted=np.stack([cond[:,0],delta@G,delta@target,
                         coins@(fr*s0*d).sum(1),coins@(gn*s0*d).sum(1),coins@(fi*s0*d).sum(1),
                         coins@((-current*L.A[:N])*(1-.9**(N+H-np.arange(N)))[:,None]*gain*d).sum(1),
                         coins.sum(1)*abs(Q*gain).sum(1).mean()],1)
    assert forecasted.shape==(PANELS,len(RIVALS))
    edges=np.stack([4+abs(delta[:,4:]*target[4:]).argmax(1),
                    4+abs(delta[:,4:20]*target[4:20]).argmax(1),
                    20+abs(delta[:,20:]*target[20:]).argmax(1)],1)
    attacks=2*coins@a[:,[site,sham]]
    armD=np.einsum('rt,tk,atk->ra',coins,Q*gain,rules/2)
    armD[:,abs(rules[:,0,0])==1]=0.
    mark()
    local,lf=one_step(s,L,pair,rules[1,0],rng.permutation(32),ndtri(qmc.Sobol(32,seed=rng).random_base2(8)))
    mark()
    return dict(state=state,rules=rules,coins=coins,local=local,lf=lf,forecast=forecasted,
                cond=cond,pop=pop,delta=delta,edges=edges,attacks=attacks,sites=np.array([site,sham]),
                pressure=a,energy=energy,armD=armD,var=var,mass=mass,current=current,target=target,
                geom=np.stack([G,smooth,atom]),w=w,timers=np.array(timers))
