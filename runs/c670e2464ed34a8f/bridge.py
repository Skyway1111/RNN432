"""Per-ray pairs outside the ten-weight model."""
from functools import cache
from pathlib import Path
import numpy as np

from az import field,response
from trial import TMP,twin_laws

BATCH=1024
TWIN_STOPS=(1,4,16,64,128)
BRANCH=("N","A","B","m","v","R","X","gain","top","norm","cubic")
MODELS=("full","R","X","gain","top","weak2","weak3","uniform","raw","single","cubic","moment")
SHAPES=((4,3),(16,3),(4,10),(16,10))


@cache
def law_data(n):
    pairs=twin_laws(n)
    return pairs,pairs[0][0]@pairs[0][1]


def forward(w,x):
    a,R,O=w
    h=np.zeros((len(O)+1,len(x),len(a)))
    for j,t in enumerate(x.T):
        np.matmul(h[j],R.T,out=h[j+1])
        h[j+1]+=t[:,None]*a
        np.maximum(h[j+1],0,out=h[j+1])
    return h,h[-1]@O.T


def softmax(z):
    q=np.exp(z-np.max(z,axis=-1,keepdims=True))
    q/=q.sum(-1,keepdims=True)
    return q


def adjoints(z):
    result=[]
    for alpha,wt in law_data(z.shape[1])[0]:
        result.append(sum((p*r)*softmax(r*z) for r,p in zip(alpha,wt)))
    return result


def backward(w,x,h,force):
    a,R,O=w
    d=len(a)
    gx=np.zeros(d)
    gR=np.zeros_like(R)
    gO=force.T@h[-1]
    back=force@O
    for j in range(len(O)-1,-1,-1):
        back*=h[j+1]>0
        gx+=x[:,j]@back
        if j:
            gR+=back.T@h[j]
            back=back@R
    return field.pack((gx,gR,gO))/len(x)


def batch(rng,n):
    x=rng.standard_normal((BATCH,n))
    return x,np.argpartition(x,-2,axis=1)[:,-2]


def unit(x):
    r=(x*x).sum(1,keepdims=True)
    return x*np.sqrt(r.mean()/r)


def standard(w,x,y):
    h,z=forward(w,x)
    q=softmax(z)
    q[np.arange(len(q)),y]-=1
    return backward(w,x,h,q)


def step(state,g,t,d,gv=None,match=None):
    w,m,v=state
    lr=.04/np.sqrt(d)*min(1.,t/16384)*max(.01,.01**(2.*t/2**20))
    if gv is None:
        gv=g
    m[:]=.9*m+.1*g
    v[:]=.999*v+.001*gv*gv
    update=m/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
    if match is not None:
        h=np.linalg.norm(update)
        if h: update*=match/h
    w[:]=(1-.001*lr)*w-lr/(1-.9**(t+1))*update
    return np.linalg.norm(update)


def begin(w,seed,d,n,stops):
    rng=np.random.default_rng([seed,d,n,0])
    state=np.zeros((3,len(w)))
    state[0]=w
    out=[]
    for t in range(stops[-1]):
        x,y=batch(rng,n)
        gradient=standard(field.unpack(state[0],d,n),x,y)
        step(state,gradient,t,d)
        if t+1 in stops: out.append(state.copy())
    return np.stack(out)


def speed():
    from time import process_time
    from az.zoo import flat,initialize
    seed=2303000
    for d,n in ((4,3),(4,10),(16,3),(16,10)):
        w=flat(initialize(seed,(d,n)))
        start=process_time()
        z=begin(w,seed,d,n,(64,128))
        print("dev",d,n,(process_time()-start)/128,np.linalg.norm(z[-1,0]-w),flush=True)


def gain(z):
    p=softmax(z)
    return p*(z-(p*z).sum(1,keepdims=True))


def top(z):
    k=z.shape[1]
    a=np.argpartition(z,-2,axis=1)[:,-2:]
    values=np.take_along_axis(z,a,1)
    high,low=(sum((r*w)*softmax(r*values) for r,w in zip(q,t)) for q,t in law_data(k)[0])
    result=np.zeros_like(z)
    np.put_along_axis(result,a,high-low,axis=1)
    return result


@cache
def cubic_nodes(n):
    pair,mu=law_data(n)
    x=np.concatenate([r for r,p in pair])
    delta=sum(s*p@(r**3) for s,(r,p) in zip((1,-1),pair))
    # Cumulants of a uniformly random convex combination of the four radii.
    center=x.mean()
    v=((x-center)**2).mean()/5
    skew=((x-center)**3).mean()/15
    b=skew/(2*v)
    step=np.sqrt(v+b*b)
    return delta,1/mu,center,((center+b-step,.5+b/(2*step)),(center+b+step,.5-b/(2*step)))


def cubic(z,kind=2):
    delta,mu,mid,quads=cubic_nodes(z.shape[1])
    out=0
    for r,wt in (quads if kind==2 else [(mid if kind==1 else mu,1.)]):
        p=softmax(r*z)
        diff=z-(p*z).sum(1,keepdims=True)
        square=diff*diff
        var=(square*p).sum(1,keepdims=True)
        h2=square-var
        if kind==0:
            out+=p*h2/2
        else:
            h3=diff*(square-3*var)-(p*diff*square).sum(1,keepdims=True)
            out+=wt*p*(h2*.5+r*h3/6)
    return delta*out


def observed(z0,seed,d,n,age,stops=TWIN_STOPS,arms=BRANCH):
    rng=np.random.default_rng([seed,d,n,age,1])
    theta=np.repeat(z0[None],len(arms),axis=0)
    pairs,mu=law_data(n)
    idx=np.arange(BATCH)
    R=slice(d,d*(d+1))
    log=np.zeros((len(arms),6))
    saved=[]
    pre=np.zeros(6)
    for j in range(1,stops[-1]+1):
        x,y=batch(rng,n)
        r=unit(x)
        gap=np.max(abs(np.sum(r*r,1)-np.sum(x*x)/BATCH))
        pre[0]=max(pre[0],gap)
        pre[1]+=np.count_nonzero(np.argpartition(r,-2,axis=1)[:,-2]!=y)
        sizeA=None
        for i,arm in enumerate(arms):
            w=field.unpack(theta[i,0],d,n)
            gv=None
            if arm=="N":
                g=standard(w,x,y)
            else:
                h,z=forward(w,r)
                if arm in ("A","B","norm"):
                    q,p=pairs[int(arm!="A")]
                    adj=sum((u*v)*softmax(u*z) for u,v in zip(q,p))
                    adj[idx,y]-=mu
                    g=backward(w,r,h,adj)
                else:
                    aa,bb=adjoints(z)
                    force=aa-bb
                    bb[idx,y]-=mu
                    g=backward(w,r,h,bb)
                    if arm=="cubic":
                        ref=backward(w,r,h,force)
                        delta=backward(w,r,h,cubic(z))
                        pre[4]+=np.linalg.norm(delta-ref)**2
                        pre[5]+=np.linalg.norm(ref)**2
                    elif arm in ("gain","top"):
                        ref=backward(w,r,h,force)
                        f=(gain if arm=="gain" else top)(z)
                        alt=backward(w,r,h,f)
                        # Most favorable scalar sign at this live state, with equal edit norm.
                        delta=alt*np.copysign(np.linalg.norm(ref)/(np.linalg.norm(alt)+1e-40),alt@ref)
                        pre[2]=max(pre[2],abs(np.linalg.norm(ref)-np.linalg.norm(delta)))
                    else:
                        delta=backward(w,r,h,force)
                    if arm=="R":
                        delta[:d]=0
                        delta[R.stop:]=0
                    if arm=="X": delta[R]=0
                    if arm=="m": gv=g.copy()
                    if arm=="v": gv=g+delta
                    else: g+=delta
                    log[i,0]+=np.linalg.norm(delta)
            size=step(theta[i],g,age+j-1,d,gv,sizeA if arm=="norm" else None)
            if arm=="A": sizeA=size
            if arm=="norm": pre[3]=max(pre[3],abs(size-sizeA))
            log[i,1]+=size
            log[i,2]+=np.linalg.norm(g)
            log[i,3]+=np.linalg.norm(g[R])
        if j in stops:
            saved.append(theta[:,0].copy())
    return np.stack(saved),log,pre


def gram(w,x,pairs):
    # Average local Gauss-Newton curvature under the two conditional laws.
    n=len(w.Wo)
    k=len(field.pack(w))
    H=np.zeros((k,k))
    uniform=H.copy()
    for start in range(0,len(x),256):
        rays=x[start:start+256]
        _,J=response.jacobian(w,rays)
        h,z=forward(w,rays)
        J-=J.mean(1,keepdims=True)
        flat=J.reshape(-1,k)
        uniform+=flat.T@flat/n
        C=np.zeros((len(rays),n,n))
        for radii,weights in pairs:
            for r,p in zip(radii,weights):
                P=softmax(r*z)
                C+=.5*p*r*r*(np.eye(n)[None]*P[:,None,:]-P[:,:,None]*P[:,None,:])
        H+=flat.T@(C@J).reshape(-1,k)
    return H/len(x),uniform/len(x)


def forces(w,x):
    h,z=forward(w,x)
    A,B=adjoints(z)
    g=A-B
    k=z.shape[1]
    pairs,_=law_data(k)
    y=z-z.mean(1,keepdims=True)
    d3,d4=[sum(s*wt@q**m for s,(q,wt) in zip((1,-1),pairs)) for m in (3,4)]
    sq=field.center(y*y)
    cube=field.center(y**3)-3*y*(y*y).mean(1,keepdims=True)
    q=d3/(2*k)*sq
    c=q+d4/(6*k)*cube
    return response.gradients(w,x,np.stack([g,gain(z),top(z),q,c,cubic(z,1),cubic(z),cubic(z,0)],1))


def drift(g,H,z,d,age,stops=TWIN_STOPS):
    inv=1/(np.sqrt(z[2]/(1-.999**age))+1e-8)
    m=np.zeros_like(g)
    x=np.zeros_like(g)
    out=[]
    for j,lr in enumerate(response.rates(d,age,stops[-1]),1):
        m=.9*m+.1*(g+x@H)
        x=(1-.001*lr)*x-lr*m*inv/(1-.9**(age+j))
        if j in stops: out.append(x)
    return np.stack(out)


def forecast(z,seed,d,n,age,panel=16384,curv=2048,stops=TWIN_STOPS):
    rng=np.random.default_rng([seed,d,n,age,2])
    x=rng.standard_normal((panel,n))
    x*=np.sqrt(n/(x*x).sum(1,keepdims=True))
    w=field.unpack(z[0],d,n)
    pairs,_=law_data(n)
    H,H0=gram(w,x[:curv],pairs)
    g=forces(w,x)
    main=g[0]
    R=np.zeros_like(main)
    R[d:d*(d+1)]=main[d:d*(d+1)]
    extra=g[1:5]
    extra=extra*((extra@main)/((extra*extra).sum(1)+1e-60))[:,None]
    model=drift(np.vstack([main,R,main-R,extra,g[5:]]),H,z,d,age,stops)
    U=H0*(np.trace(H)/np.trace(H0))
    flat=drift(main[None],U,z,d,age,stops)
    raw=drift(main[None],np.zeros_like(U),z,d,age,stops)
    result=np.concatenate([model[:,:7],flat,raw,model[:,7:]],axis=1)
    return result


def dev(seed,d,n,age):
    from az.zoo import flat,initialize
    from time import process_time
    t0=process_time()
    w=flat(initialize(seed,(d,n)))
    z=begin(w,seed,d,n,(age,))[0]
    print("dev",seed,d,n,age,"prefix",process_time()-t0,"norm",np.linalg.norm(z[0]),flush=True)
    t0=process_time()
    pred=forecast(z,seed,d,n,age)
    print("forecast",process_time()-t0,"range",np.max(abs(pred)),flush=True)
    t0=process_time()
    obs,log,check=observed(z,seed,d,n,age)
    print("post",process_time()-t0,"checks",check,flush=True)
    return z,pred,obs,log


def pilot(nseeds=1,shapes=SHAPES,age=4096):
    for d,n in shapes:
        batch=[dev(2303000+k,d,n,age) for k in range(nseeds)]
        z,pred,obs,log=map(np.stack,zip(*batch))
        R=slice(d,d*(d+1))
        deltas=obs-obs[:,:,BRANCH.index("B"):BRANCH.index("B")+1]
        test=deltas[:,:,1,R]
        for i,t in enumerate(TWIN_STOPS):
            print("step",t,"norm",np.linalg.norm(test[:,i]))
            for key,data in (("pred",pred),("arm",deltas)):
                e=data[:,i,:,R]
                target=test[:,i,None]
                correct=.5+.5*np.sign(e)*np.sign(target)
                rel=((e-target)**2).sum((0,2))/(target*target).sum()
                dot=(e*target).sum((0,2))/(target*target).sum()
                print(key,"sign",np.round(correct.mean((0,2)),3),"mse",rel.round(3),"gain",dot.round(3))
        np.savez(TMP/f"bridge_dev_{d}_{n}_{age}.npz",z=z,pred=pred,obs=obs,log=log)


if __name__=="__main__":
    import sys
    pilot(int(sys.argv[1]),[(int(sys.argv[2]),int(sys.argv[3]))] if len(sys.argv)>3 else SHAPES)
