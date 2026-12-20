"""Pre-release scores and counterfactual states. No suffix data."""
import numpy as np
from scipy.optimize import brentq
from experiments.quartet import prefixes
from study import rng

A,R,O = slice(16),slice(16,272),slice(272,None)
E,H,I = range(3)
FITSIZE = 16384
RIDGE = 1e-4
NAMES = ("native","rms","loss","m0","vI","yoke","joint","refit","refitY")
# Ordinary yoke is the donor and thus identical to its parent. RMS already targets ordinary.
DUP = {1:0,5:0,8:7}
YOKES = ((0,5),(7,8))

def rms(z):
    return np.sqrt(np.mean(z*z))

def spread(z):
    return rms(z-z.mean(1,keepdims=True))

def split(w):
    return w[A],w[R].reshape(16,16),w[O].reshape(10,16)

def hidden(w,x):
    a,r,_=split(w)
    h=np.zeros((len(x),16))
    for u in x.T:
        h=np.maximum(h@r.T+u[:,None]*a,0)
    return h

def target(x):
    return x.argsort(1)[:,-2]

def panels(i):
    g=rng(i,5)
    fit,test=g.normal(size=(2,FITSIZE,10))
    return (fit,target(fit)),(test,target(test))

def center(z,y):
    v=z[np.arange(len(y)),y,None]
    return z-v

def nll(d,b=1):
    q=b*d
    m=q.max(1)
    return (m+np.log(np.exp(q-m[:,None]).sum(1))).mean()

def temp(d):
    def deriv(b):
        p=b*d
        e=np.exp(p-p.max(1,keepdims=True))
        return ((e*d).sum(1)/e.sum(1)).mean()
    assert deriv(0)<0 and deriv(128)>0
    return brentq(deriv,0,128)

def logits(w,x):
    return hidden(w,x)@split(w)[2].T

SCORES = ("A","confidence","CE","tempCE","temp","hRMS","zRMS","gapRMS","top1error","hActive")
def score(w,x,y,b=1.0):
    h=hidden(w,x)
    z=h@split(w)[2].T
    top=z.argmax(1)
    d=center(z,y)
    c=(1/np.exp(z-z.max(1,keepdims=True)).sum(1)).mean()
    gap=np.diff(np.partition(z,-2)[:,-2:],axis=1)
    return np.array([(top==y).mean(),c,nll(d),nll(d,b),b,rms(h),spread(z),
                     rms(gap),(top==x.argmax(1)).mean(),(h>0).mean()])

def solve(h,t):
    g=h.T@h
    return np.linalg.solve(g+RIDGE*g.trace()/16*np.eye(16),h.T@t).T

def shared_v(s):
    out=np.empty(432)
    for k in A,R,O:
        out[k]=s[I,2,k].mean()
    return out

def plan(s,fit):
    """One-time release interventions. All return to the same AdamW at step 8192."""
    x,y=fit
    reps=np.array([hidden(u[0],x) for u in s])
    z=np.array([h@split(u[0])[2].T for h,u in zip(reps,s)])
    d=np.array([center(v,y) for v in z])
    b=np.array([temp(q) for q in d])
    floor=max(nll(q,t) for q,t in zip(d,b))
    level=floor+.05*(np.log(10)-floor)
    gain=np.array([brentq(lambda c:nll(q,c)-level,0,t) for q,t in zip(d,b)])
    hv=np.array([rms(h) for h in reps])
    zv=np.array([spread(v) for v in z])
    ref=shared_v(s)
    out=np.stack([s]*len(NAMES))
    out[1,:,0,O]*=(zv[I]/zv)[:,None]
    out[2,:,0,O]*=gain[:,None]
    out[3,:,1]=0
    out[4,:,2]=ref
    out[6:,:,1]=0
    out[6:,:,2]=ref
    gauges=hv[I]/hv
    probe=[]
    for j,(h,g) in enumerate(zip(reps,gauges)):
        out[6:,j,0,A]*=g
        out[6,j,0,O]*=zv[I]/zv[j]/g
        f=solve(h*g,np.eye(10)[y]-.1)
        mult=zv[I]/spread((h*g)@f.T)
        out[7:,j,0,O]=(f*mult).ravel()
        probe.append(mult)
    for u,v in DUP.items():
        np.testing.assert_array_equal(out[u,I],out[v,I])
    return out,np.stack((b,gain,hv,zv,gauges,probe,[level]*3),1)

QUART = ("directed","both","four","single","dOverRMS","span","active","pairA","maxOrder","secondOrder")
def mixed(w,data):
    """Exact nonlinear response by overlapping a drive interval and a final-input interval."""
    p,x,a,b,wt=data
    n=len(p)
    wi,r,o=split(w)
    d=(hidden(w,p.reshape(2*n,9))@r.T).reshape(n,2,16)
    cut=-x[:,:,None]*wi
    width=np.minimum(d.max(1),cut.max(1))-np.maximum(d.min(1),cut.min(1))
    f=np.sign((d[:,0]-d[:,1])*wi)*np.maximum(width,0)/4
    interaction=((o[a]-o[b])*f).sum(1)
    z=np.maximum(0,d[:,:,None,:]+x[:,None,:,None]*wi)@o.T
    rows=np.arange(n)
    signs=np.array([[1,-1],[-1,1]])
    contrast=(z[rows,:,:,a]-z[rows,:,:,b])*signs
    y=np.where(signs>0,a[:,None,None],b[:,None,None])
    wins=z.argmax(-1)==y
    pair=contrast>0
    v=spread(z.reshape(-1,10))
    vals=np.stack([interaction>0,pair.all((1,2)),wins.all((1,2)),wins.mean((1,2)),
                   interaction/v,np.linalg.norm(f,axis=1),np.any(f!=0,axis=1),
                   pair.mean((1,2)),pair[:,:,0].mean(1),pair[:,:,1].mean(1)],1)
    return wt@vals,f

def hidden_interaction(w,data,train):
    """Read out ordered leader identity solely from the mixed difference; no native O used."""
    _,f=mixed(w,train)
    _,_,a,b,wt=train
    q=np.sqrt(wt[:,None])
    o=solve(f*q,(np.eye(10)[a]-np.eye(10)[b])*q)
    _,f=mixed(w,data)
    _,_,a,b,wt=data
    z=f@o.T
    target=np.eye(10)[a]-np.eye(10)[b]
    return [1-wt@np.square(z-target).sum(1)/2,wt@((z*target).sum(1)>0)]

def prerelease(i,s):
    fit,test=panels(i)
    out,factors=plan(s,fit)
    fc=[]
    for arm in [0,1,2,6,7]:
        row=[]
        for j,w in enumerate(out[arm,:,0].astype(float)):
            b=factors[j,0] if arm==0 else 1
            row.append(score(w,*test,b))
        fc.append(row)
    check=np.array([[[rms(h:=hidden(w,fit[0])),spread(z:=h@split(w)[2].T),
                       nll(center(z,fit[1]))] for w in out[k,:,0].astype(float)]
                    for k in [0,1,2,6,7]])
    g=rng(i,6)
    q=prefixes(g,8192)
    t=prefixes(g,8192)
    mixedscores=np.array([[mixed(w,q)[0] for w in out[k,:,0].astype(float)] for k in [0,7]])
    hiddenfit=np.array([hidden_interaction(w,q,t) for w in out[0,:,0].astype(float)])
    return dict(out=out, factors=factors, sc=np.array(fc), check=check, quart=mixedscores, mixedfit=hiddenfit)

def release_checks(p):
    c=p["check"]
    np.testing.assert_allclose(c[2,:,2],p["factors"][:,6],rtol=5e-5)
    np.testing.assert_allclose(c[[1,3,4],:,1],c[0,I,1],rtol=5e-5)
    np.testing.assert_allclose(c[3:,:,0],c[0,I,0],rtol=5e-5)
    assert np.isfinite(p["sc"]).all() and np.isfinite(p["quart"]).all()
