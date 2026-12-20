"""Exact sampling of the weighted quartet law and physical readout derivatives."""
import numpy as np
from scipy.special import ndtr, ndtri, softmax
from spec import *

ST = np.array([1.,-1.,-1.,1.])

def quartets(rng,n):
    # Sending the max of ten to slot 9 gives density proportional to 1-Phi(M).
    chunks = []
    left = n
    while left:
        x = rng.standard_normal((left+max(16,left//64),10))
        m,i = x.argmax(1),np.arange(len(x))
        x[i,m],x[:,-1] = x[:,-1].copy(),x[i,m]
        b,a = x[:,:9].argsort(1)[:,-2:].T
        high,low = ndtr(-x[i,a]),ndtr(x[i,b])
        accepted = high*rng.random(len(x)) < low
        chunks.append(x[accepted][:left])
        left -= len(chunks[-1])
    x = np.concatenate(chunks)
    b,a = x[:,:9].argsort(1)[:,-2:].T
    i = np.arange(n)
    low = ndtri(ndtr(x[i,b])*rng.random(n))
    q = np.repeat(x[:,None],4,1)
    q[:,1::2,-1] = low[:,None]
    q[i,2:,a],q[i,2:,b] = q[i,2:,b],q[i,2:,a]
    y = np.where(ST>0,a[:,None],b[:,None])
    return q,y

def panel(seed,nq,ni=0):
    rng = np.random.default_rng(seed)
    q,y = quartets(rng,nq)
    x = rng.standard_normal((ni,10))
    return q,y,x

def split(w):
    return w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)

def hidden(x,w):
    a,r,_ = split(w)
    xs = x.reshape(-1,10)
    h = np.maximum(xs[:,:1]*a,0.)
    for k in range(1,10):
        h = np.maximum(h@r.T+xs[:,k,None]*a,0.)
    return h.reshape(*x.shape[:-1],16)

def cells(z,y,double=True):
    i,k = np.arange(len(y))[:,None],np.arange(4)
    other = y[:,[1,0,3,2]]
    out = z.copy()
    out[i,k,y] = out[i,k,other] = -np.inf
    external = out.argmax(-1)
    actual = z[i,k,y]
    pair = actual-z[i,k,other]
    rival = (2. if double else 1.)*(actual-z[i,k,external])
    within = pair<=rival
    bottleneck = np.minimum(pair,rival)
    j = bottleneck.argmin(1)
    return pair, np.where(within,other,external), within, bottleneck, j

def margin_grad(h,z,y,sigma,double=True):
    pair,other,within,bottleneck,j = cells(z,y,double)
    i,k = np.arange(len(y)),np.arange(4)
    m = bottleneck[i,j]
    prob = np.exp(-.5*(m/sigma)**2)
    if np.ndim(sigma):
        prob /= sigma
    prob /= max(prob.sum(),1e-100)
    # Derivative of the active cell and of the four-way signed pair average.
    traffic = np.zeros_like(z)
    weights = prob*np.where(within[i,j] | (not double),1.,2.)
    traffic[i,j,y[i,j]] = weights
    traffic[i,j,other[i,j]] = -weights
    grad = lambda t: t.reshape(-1,10).T@h.reshape(-1,16)
    gm = grad(traffic)
    traffic.fill(0)
    traffic[i[:,None],k,y] = prob[:,None]/4
    traffic[i[:,None],k,y[:,[1,0,3,2]]] = -prob[:,None]/4
    gd = grad(traffic)
    return gd,gm,(prob@within[i,j],prob@(other[i,j]==9),prob@pair.mean(1),prob@m)

def derive(w,q,y,x,local=False):
    h = hidden(q,w)
    o = split(w)[2]
    z = h@o.T
    logits = hidden(x,w)@o.T
    gaps = np.diff(np.sort(logits,axis=1)[:,-2:],axis=1)
    sigma = max(.25*np.sqrt(np.mean(gaps**2)),1e-12)
    if local:
        sigma = np.maximum(.1*np.sqrt(z.var(-1).mean(-1)),1e-12)
    gd,gm,stats = margin_grad(h,z,y,sigma)
    gt = gm-gd
    gu = margin_grad(h,z,y,sigma,False)[1]
    dz = -softmax(z,axis=-1)
    dz[np.arange(len(y))[:,None],np.arange(4),y] += 1.
    hh = h.reshape(-1,16)
    gc = dz.reshape(-1,10).T@hh/len(hh)
    gl = np.zeros_like(gm)
    gl[-1] = gm[-1]
    cov = hh.T@hh/len(hh)
    inv = np.linalg.inv(cov+np.eye(16)*RIDGE*max(cov.trace()/16,1e-25))
    gradients = dict(D=gd,T=gt,M=gm,U=gu,C=gc,S=np.roll(gm,1,0),A=-gm,L=gl)
    # Each q is a unit Frobenius move, and p is its dual response scaled so p.q=1.
    qdirs,ps = {},{}
    def normalize(label,g,delta):
        norm = np.linalg.norm(delta)
        if norm==0 or abs(np.sum(g*delta))<1e-24:
            qdirs[label] = ps[label] = np.zeros(160)
        else:
            qdirs[label] = (delta/norm).ravel()
            ps[label] = g.ravel()/(g.ravel()@qdirs[label])
    for name,g in gradients.items():
        normalize(name,g,g@inv)
    for name,g,against in [('d',gd,gt),('t',gt,gd)]:
        u,v = g@inv,against@inv
        proj = (u*against).sum()/max((v*against).sum(),1e-30)
        normalize(name,g,u-proj*v)
    cos = np.sum(gd*(gt@inv))/max(np.sqrt(np.sum(gd*(gd@inv))*np.sum(gt*(gt@inv))),1e-30)
    return ps,qdirs,np.stack([gd,gt,gm]),np.array([np.mean(sigma),cos,*stats]),cov

def crossing(w,q,y,qd,names=BASE):
    h = hidden(q,w)
    z = h@split(w)[2].T
    i,k = np.arange(len(y))[:,None],np.arange(4)
    val = z[i,k,y,None]-z
    val[i,k,y] = np.inf
    ok = val.min((1,2))>0
    h,val,y = h[ok],val[ok],y[ok]
    h = h.reshape(-1,16)
    i = np.arange(len(y))[:,None]
    limit = CAP*np.linalg.norm(w[272:])
    index = (len(y)-1)//20
    doses,diag = {},[]
    for name in names:
        dz = (h@qd[name].reshape(10,16).T).reshape(len(y),4,10)
        slope = dz[i,k,y,None]-dz
        exits = np.divide(-val,slope,out=np.full_like(val,np.inf),where=slope<0).min((1,2))
        raw = np.partition(exits,index)[index] if len(y) else np.inf
        dose = min(raw,limit) if np.isfinite(raw) else 0.
        doses[name] = dose
        diag.append((len(y),np.sum(exits<=dose),not np.isfinite(raw),np.isfinite(raw) and raw>limit,dose))
    return doses,np.array(diag)

def design(w,cal,fit,local=False):
    ps,qs,gt,desc,cov = derive(w,*cal,local=local)
    ds,diagnostics = crossing(w,*fit[:2],qs)
    p,q = np.zeros((2,len(ARMS),2,160))
    u = np.zeros((len(ARMS),160))
    for i,label in enumerate(ARMS[1:],1):
        a = label[-1]
        dose = ds['M'] if label[0]=='e' else ds[a]
        if dose==0 or not np.any(qs[a]):
            continue
        u[i] = qs[a]*dose
        if label[0]!='p':
            for k,b in enumerate('dt' if a in 'dt' else a):
                p[i,k],q[i,k] = ps[b],qs[b]
    matrix = p@q.transpose(0,2,1)
    active = np.linalg.norm(p,axis=-1)>0
    assert np.max(abs(matrix-np.eye(2)[None]*active[:,:,None])) < 2e-8
    return dict(delta=u,p=p,q=q,g=gt,stats=desc,cov=cov,fit=diagnostics)

if __name__=='__main__':
    from time import monotonic
    import sys
    for j in map(int,sys.argv[1:]):
        tic = monotonic()
        prefix = [read(file('prefix',j,age))['s'][:,0].astype(float) for age in AGES]
        bundles = {age:[] for age in AGES}
        for i in range(GROUP):
            seed = START+GROUP*j+i
            cal = panel(seed+2000,NCAL,NCAL)
            fit = panel(seed+3000,NDOSE)
            for age,w in zip(AGES,prefix):
                bundles[age].append(design(w[i],cal,fit))
        for age,rows in bundles.items():
            store(file('design',j,age),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        print(j,'elapsed',monotonic()-tic)
