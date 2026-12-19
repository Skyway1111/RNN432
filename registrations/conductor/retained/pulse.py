"""Predict the destination of local perturbations through coupling of the training gradients."""
from pathlib import Path
from time import process_time
import sys,numpy as np
from az import field,response,zoo
import bridge as b
ROOT=Path(__file__).resolve().parent
STOPS=np.array([0,1,4,16,64,256,1024])
DEV=ROOT/'dev2';DEV.mkdir(exist_ok=True)
EPS=.005
def unit(x):
    norm=np.linalg.norm(x)
    return x/norm if norm>1.e-9 else np.zeros_like(x)
def tangent(w,d,n):
    I=np.eye(d)
    return w[:,None]*np.concatenate([I,(I[:,None,:]-I[None,:,:]).reshape(-1,d),np.tile(-I,(n,1))])
def projection(A):
    U,v,Q=np.linalg.svd(A,full_matrices=False)
    B=Q[v>max(1e-10,1.e-10*v.max())]
    return B.T@B
def modes(H,S):
    val,U=response.modes(H,S)
    return val,S[:,None]*U,U.T/S
def transfer(mode,age,d):
    v,U,Q=mode
    schedule=response.rates(d,age,STOPS[-1])
    p=response.propagate(np.clip(v,0.,37./schedule.max()),schedule,age,displacement=1.)[STOPS]
    return (U*p[:,None])@Q
def shapes(z,s,d,n,age):
    w,v=z[0],z[2]
    net=field.unpack(w,d,n)
    x=np.random.default_rng([3459000,s,d,n]).normal(size=(4096,n))
    H,K=response.curvature(net,x)
    S=response.scale(v,age)
    if np.trace(K)>0:K*=np.trace(H)/np.trace(K)
    M=modes(H,S)
    T=transfer(M,age,d)
    D=transfer(modes(np.diag(H.diagonal()),S),age,d)
    C=transfer(modes(K,S),age,d)
    s0=np.sqrt((H.diagonal()@S**2)/max(np.trace(H),1e-12))
    I=transfer(modes(H,np.full_like(S,max(s0,1e-6))),age,d)
    G=projection((tangent(w,d,n)/S[:,None]).T)*S[:,None]/S
    return T,D,C,I,G,H,M[0],S
def design(z,s,d,n,age=4096):
    rng=np.random.default_rng([3459001,s,d,n])
    rec=d+np.arange(d*d)
    e=rng.choice(rec)
    T,D,C,I,G,H,eig,S=shapes(z,s,d,n,age)
    A=T[-2]
    l=len(A)
    F=np.eye(l)
    a=F[e]
    off=rec[rec!=e]
    j=off[np.argmax(abs(A[e,off]))]
    single=F[j]*(1. if A[e,j]>=0 else -1.)
    hi=rec[np.argmax(A.diagonal()[rec])]
    lo=rec[np.argmin(A.diagonal()[rec])]
    V=np.stack([unit(v) for v in [a,H[e],G[e],C[-2,e],I[-2,e]]])
    P=F-projection(V)
    delayed=unit(P@(P@A[e]))
    rand=unit(P@rng.normal(size=l))
    if not delayed.any():delayed=unit(P@rng.normal(size=l))
    assert np.max(abs(V@delayed))<1.e-8
    launch=min(.20,abs(A[e]@delayed)/(2*max(.20,A[e,e])))
    rev=unit(delayed-launch*a)
    sham=unit(rand-launch*a)
    edited=np.stack([a,F[hi],F[lo],single,delayed,rand,rev,sham])
    at=np.array([e,hi,lo,e,e,e,e,e])
    def model(q):
        return edited@q.swapaxes(-1,-2)
    forecasts=np.stack([model(q) for q in (T,D,C,I,np.broadcast_to(G,T.shape),np.broadcast_to(F,T.shape))])
    assert np.isfinite(forecasts).all()
    idx=np.arange(len(at))
    info=np.stack([z[0],z[1],z[2],H.diagonal(),G.diagonal(),S])
    inputs=np.random.default_rng([3459002,s,d,n]).normal(size=(512,n))
    p,J=response.jacobian(field.unpack(z[0],d,n),inputs)
    Jp=J-np.einsum('mn,mnd->md',p,J)[:,None]
    pool=np.sqrt(p)[:,:,None]*Jp
    test=(pool.reshape(-1,l).T@pool.reshape(-1,l))/len(inputs)
    return dict(site=e,j=j,at=at,seed=s,d=d,n=n,age=age,start=z,edit=edited,pred=forecasts,
                src=info,rank=V,tap=STOPS,evalH=test,launch=launch,eig=eig)
def run(f,limit=1024):
    age=int(f['age']);s=int(f['seed']);d=int(f['d']);n=int(f['n'])
    z=f['start'];delta=f['edit']
    B=len(delta)
    q=np.broadcast_to(z,(B,2,*z.shape)).copy()
    q[:,0,0]+=EPS*delta
    q[:,1,0]-=EPS*delta
    rng=np.random.default_rng([3459003,s,d,n])
    out=[q.copy()]
    for t in range(limit):
        x,y=b.batch(rng,n)
        for state in q.reshape(-1,3,len(z[0])):
            g=b.standard(field.unpack(state[0],d,n),x,y)
            b.step(state,g,t+age,d)
        if t+1 in STOPS:out.append(q.copy())
    return np.stack(out)
def probe(s,d,n):
    t=process_time()
    p=DEV/f'{d}_{n}_{s}.npz'
    if p.exists():return
    if d==16 and n==10:z=np.load(ROOT.parent/'steer'/f'{s}.npz')['start']
    else:z=b.begin(zoo.flat(zoo.initialize(s,(d,n))),s,d,n,[4096])[0]
    f=design(z,s,d,n)
    i=np.arange(len(f['at']))
    get=lambda a:a[:,i,f['at']]
    print('forecast',s,d,n,'max',f['eig'][0],'=>',np.round(get(f['pred'][0])[-2],4),'cpu',process_time()-t,flush=True)
    out=run(f)
    y=(out[:,:,0,0]-out[:,:,1,0])/(2*EPS)
    print('observed',s,d,n,'=>',np.round(get(y)[-2],4),'final',np.round(get(y)[-1],4),'cpu',process_time()-t,flush=True)
    np.savez_compressed(p,**f,obs=out)
if __name__=='__main__':
    for i in range(int(sys.argv[1])):
        for d,n in [(2,2),(4,3),(16,10)]:probe(2304000+i,d,n)
