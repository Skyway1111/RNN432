"""Projected soft objectives. All directions are chosen without test prefixes."""
from scipy.optimize import brentq, root
from scipy.special import expit,logsumexp,ndtr,softmax
from common import *

NAMES=('GA','GB','sham','T1','dual','lateGA','lateGB','onlyG','minusA','minusB',
       'slopeGA','slopeGB','tangentGA')
MATCHED=NAMES.index('slopeGA')

def activations(w,x):
    a,r,o=unpack(w)
    h=[np.zeros((len(x),16))]
    for t in x.T:
        h.append(np.maximum(h[-1]@r.T+t[:,None]*a,0))
    return h,h[-1]@o.T

def labels(x):
    return np.argsort(x,axis=1,kind='stable')[:,-2]

def loss(w,x,y):
    z=activations(w,x)[1]
    return (logsumexp(z,axis=1)-z[np.arange(len(x)),y]).mean()

def gradient(w,x,y):
    _,r,o=unpack(w)
    h,z=activations(w,x)
    p=softmax(z,axis=1)
    p[np.arange(len(x)),y]-=1
    p/=len(x)
    go=p.T@h[-1]
    adj=p@o
    ga=np.zeros(16)
    gr=np.zeros_like(r)
    for t in range(9,-1,-1):
        adj*=h[t+1]>0
        ga+=x[:,t]@adj
        if t:
            gr+=adj.T@h[t]
            adj=adj@r
    return np.r_[ga,gr.ravel(),go.ravel()]

def adam(s,g,t):
    w,m,v=s
    m=.9*m+.1*g
    v=.999*v+.001*g*g
    lr=rate(t)
    w=(1-.001*lr)*w-lr/(1-.9**(t+1))*m/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
    return w,m,v

def rewards(w,x):
    _,r,o=unpack(w)
    h,z=activations(w,x)
    j=np.arange(len(x))
    a,b=x[:,:9].argsort(kind='stable')[:,[-1,-2]].T
    m,s=x[j,a],x[j,b]
    f=((x[:,9]>m).astype(float)-(x[:,9]<s)+ndtr(s)-ndtr(-m))*.5
    I=np.eye(10)
    rews=f[:,None]*(I[a]-I[b]),I[labels(x)]
    gradients=[]
    levels=[]
    for T in (.25,1.):
        p=softmax(z/T,axis=1)
        signals=[]
        for pay in rews:
            ev=(p*pay).sum(1,keepdims=True)
            levels.append(ev.mean())
            signals.append(p*(pay-ev))
        if T==.25:
            q=expit((z[j,a]-z[j,b])/T)
            levels.append(((2*q-1)*f).mean())
            signals.append((2*q*(1-q))[:,None]*rews[0])
        for signal in signals:
            adj=(signal@o)/(len(x)*T)
            gr=np.zeros_like(r)
            for k in range(10,1,-1):
                adj*=h[k]>0
                gr+=adj.T@h[k-1]
                adj=adj@r
            gradients.append(gr.ravel())
    return np.stack(gradients),np.array(levels)

def unit(v):
    length=np.linalg.norm(v,axis=-1,keepdims=True)
    assert np.all(length>1.e-16)
    return v/length

def project(v,Q):
    return unit(v-v@Q@Q.T)

def basis(*columns):
    q,r=np.linalg.qr(np.stack(columns,axis=1))
    assert min(abs(np.diag(r)))>1.e-13
    return q

def center_step(delta,g):
    q=unit(g[R])
    perpendicular=delta[R]-q*(q@delta[R])
    c=delta.copy()
    c[R]-=.04*perpendicular
    return c,.28*np.linalg.norm(perpendicular)

def opposed(u):
    return unit(np.stack([u[0]-u[1],u[0]-u[2]]))

def propose(scores,sham,q):
    early=project(scores,q)
    late=project(scores,q[:,:2])
    return np.stack([*opposed(early),project(sham,q),unit(early[3]-early[4]),*opposed(late),
                     early[0],-early[1],-early[2]])

def pair(center,radius,direction):
    ans=np.stack([center,center])
    ans[0,R]+=radius*direction
    ans[1,R]-=radius*direction
    return ans

def match(center,radius,direction,axis,x,y):
    target=unit(axis-direction*(axis@direction))
    def at(theta):
        return pair(center,radius,np.cos(theta)*direction+np.sin(theta)*target)
    def gap(theta):
        hi,lo=at(theta)
        return loss(hi,x,y)-loss(lo,x,y)
    left,right=(0.,np.pi/2) if gap(0)*gap(np.pi/2)<=0 else (-np.pi/2,0.)
    theta=brentq(gap,left,right,xtol=1.e-13)
    return at(theta),np.cos(theta)

def double_match(w,delta,g,cal0,radius,scores,batches,value=loss):
    # Match both native slopes. Use the same edit distance in the smaller free subspace.
    q=basis(g[R],cal0)
    e=delta[R]-q@(q.T@delta[R])
    shrink=.04*(radius/.28)**2/(e@e)
    assert 0<shrink<2
    center=w+delta
    center[R]-=shrink*e
    radius=np.sqrt((2*shrink-shrink**2)*(e@e))
    slopes=[gradient(center,x,y)[R] for x,y in batches]
    Q=basis(g[R],delta[R],cal0,*slopes)
    direction=opposed(project(scores,Q))[0]
    axes=Q[:,-2:]
    def at(z):
        return pair(center,radius,unit(direction+axes@z))
    def gaps(z):
        hi,lo=at(z)
        return np.array([value(hi,x,y)-value(lo,x,y) for x,y in batches])
    res=root(gaps,np.zeros(2),tol=1.e-10)
    if np.max(abs(gaps(res.x)))>1.e-10:
        raise RuntimeError(f'Double loss match failed: {res.message}, {gaps(res.x)}')
    return at(res.x),1/np.sqrt(1+res.x@res.x)

def balance(w,delta,g,scores,sham,x,xc):
    center,radius=center_step(delta,g)
    center+=w
    y,yc=labels(x),labels(xc)
    g1=gradient(center,x,y)[R]
    cal0=gradient(w,xc,yc)[R]
    q=basis(g[R],delta[R],g1)
    dirs=propose(scores,sham,q)
    arms=[]; align=[]
    for j,v in enumerate(dirs):
        if j==4:
            z,a=double_match(w,delta,g,cal0,radius,scores,[(x,y),(xc,yc)])
            arms.append(z); align.append(a)
        z,a=match(center,radius,v,q[:,2],x,y)
        arms.append(z); align.append(a)
    arms.extend(pair(center,radius,v) for v in dirs[[4,5,0]])
    arms=np.stack(arms)
    assert len(arms)==len(NAMES)
    actual=arms-w
    edit=actual-delta
    np.testing.assert_allclose(edit[:,:,:16],0,atol=1.e-14)
    np.testing.assert_allclose(edit[:,:,272:],0,atol=1.e-14)
    ce=np.array([[loss(z,x,y) for z in pair_] for pair_ in arms])
    calibration=np.array([[loss(z,xc,yc) for z in pair_] for pair_ in arms])
    resid=np.array([np.max(abs(np.linalg.norm(actual,axis=2)-np.linalg.norm(delta))),
                    np.ptp(np.linalg.norm(edit,axis=2)),np.max(abs(edit@g)),
                    np.max(abs(np.diff(ce[:MATCHED],axis=1))),abs(calibration[4,0]-calibration[4,1]),
                    max(abs(edit[4,:,R]@cal0))])
    assert max(resid)<1.e-9,resid
    return arms,dict(ce=ce,cal=calibration,resid=resid,align=np.array(align),
                     effective=(arms[:,0,R]-arms[:,1,R])@scores[:3].T)

def forecast(i,t,s,offset):
    batches=stream(i,t,offset).standard_normal((32,1024,10),dtype=np.float32).astype(float)
    gs=np.stack([gradient(s[0],x,labels(x)) for x in batches])
    delta=(adam(s,gs,t)[0]-s[0]).mean(0)
    g=gs.mean(0)
    x=stream(i,t,offset+1).standard_normal((32768,10))
    sham=stream(i,t,offset+2).standard_normal(256)
    scores,levels=rewards(s[0]+delta,x)
    c,radius=center_step(delta,g)
    b=batches[:8].reshape(-1,10)
    q=basis(g[R],delta[R],gradient(s[0]+c,b,labels(b))[R])
    dirs=propose(scores,sham,q)
    # Late root is approximated by projecting the already normalized contrast.
    v=np.vstack([dirs[:4],project(dirs[4:6],q),dirs[6:],dirs[[4,5,0]]])
    return dict(delta=delta,g=g,scores=scores,levels=levels,sham=sham,
                pred=2*radius*v@scores[:3].T)
