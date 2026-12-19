"""Readout intervention. Separate the forward residual, backward path and their interaction."""
from cross import *
ARMS='NFBOIMXPRSZGQW'
STOPS=(0,1,4,16,64)
ENDS=(128,256,1024)
HELD=ROOT/'test'
HELD.mkdir(exist_ok=True)
P2=ROOT/'dev2';P2.mkdir(exist_ok=True)

def mask(U,q,seed,age):
    v,e=rank(U,q)
    gen=np.random.default_rng([3469002,seed,age])
    r=gen.normal(size=16)
    r-=e*(e@r)/(e@e)
    r*=np.linalg.norm(e)/np.linalg.norm(r)
    return e,r,gen.choice((-1,1),64)

def simple(u,q):
    v,e=rank(u,q)
    x=np.random.default_rng(3469010).normal(size=(1024,10))
    h,z=b.forward(field.unpack(u[0],16,10),x)
    D=h[-1]@e
    r=(b.softmax(z+D[:,None]*v)-b.softmax(z))@v
    return v,(r@D)/max(D@D,1.e-15)

def fast(z,g,t,n,eta):
    m,w=.9**n,.999**n
    z[1]=m*z[1]+(1-m)*g
    z[2]=w*z[2]+(1-w)*g*g
    z[0]-=eta*(.001*z[0]+z[1]/(1-.9**(t+n))/(np.sqrt(z[2]/(1-.999**(t+n)))+1e-8))

def update(model,x,y,arm,t,n,eta,e,r,sign,price,detail,cheap):
    hd,heads=model
    net,h,O,logit,p,go=gradients(hd,heads,x,y)
    b0=p[0]@O[0]
    P=p[1]-p[0]
    V=O[1]-O[0]
    if arm=='N':a=b0.copy()
    if arm=='F':a=p[1]@O[0]
    if arm=='B':a=p[0]@O[1]
    if arm=='O':a=p[1]@O[1]
    if arm=='G':a=P@O[0]+p[0]@V
    if arm in 'QW':
        v,c=cheap
        D=h[-1]@e
        z=logit[0]
        penalty=c*D if arm=='Q' else (b.softmax(z+D[:,None]*v)-b.softmax(z))@v
        a=b0+penalty[:,None]*e
    if arm=='X':a=b0+P@O[0]+p[0]@V
    if arm=='M':a=b0+P@O[1]
    if arm in 'IZ':a=P@V
    if arm in 'PRS':
        u={'P':e,'R':r,'S':abs(e)}[arm]
        a=(h[-1]@u)[:,None]*u
    R=net.Wh
    calc=lambda u:hidden(x,h,R,u)
    alter=arm in 'IPRSZG'
    do=lambda z,g:fast(z,g,t,n,eta) if n!=1 else b.step(z,g,t,16)
    diag=np.zeros(7)
    if detail or alter or arm=='O':
        g0=calc(b0.copy())
        d=1./(np.sqrt(hd[2]/(1-.999**t))+1e-8)
    if alter:
        v=calc(a)
        w=np.linalg.norm(d*v)
        if arm=='I':price[0]=w
        if arm!='I':v=v*((sign if arm=='Z' else 1.)*price[int(arm=='G')]/w if w>1.e-15 else 0.)
        g=g0+v
    else:
        g=calc(a)
    if arm=='O':price[1]=np.linalg.norm(d*(g-g0))
    if detail:
        alt=hd.copy()
        do(alt,g0)
        diag[0]=np.linalg.norm(g-g0)
        diag[1]=np.linalg.norm(d*(g-g0))
        diag[2]=np.sum((logit[1]-logit[0])*P,axis=-1).mean()
        diag[3]=np.mean(((h[-1]@e)**2))
        diag[4]=np.sum((V-(V@e)[:,None]*e[None]/(e@e))**2)/max(1.e-30,(V*V).sum())
        diag[5]=np.linalg.norm(a)
    do(hd,g)
    for z,w in zip(heads,go):do(z,w)
    if detail:diag[6]=np.linalg.norm(hd[0]-alt[0])
    return price,diag

def pulse(u,seed,age,q,block=0,root=None,controls=ARMS):
    if root is None:root=3469001 if block else 3469000
    rng=np.random.default_rng([root,seed,age])
    rates=response.rates(16,age,64)
    allstates=[initialize(u,q) for _ in controls]
    e,r,sign=mask(u,q,seed,age)
    cheap=simple(u,q)
    snapshots=[];record=[];new=[]
    def save():
        snapshots.append(np.stack([join(hd,r[0]) for hd,r in allstates]))
        new.append(allstates[controls.index('O')][1][1].copy())
    save()
    t=0
    while t<64:
        n=min(block or 1,next(i-t for i in STOPS if i>t))
        x,y=b.batch(rng,10)
        eta=rates[t:t+n].sum()
        price=[0.,0.]
        stats=[]
        for arm,model in zip(controls,allstates):
            price,diag=update(model,x,y,arm,age+t,n,eta,e,r,sign[t],price,not block,cheap)
            stats.append(diag)
        if not block:record.append(np.stack(stats))
        t+=n
        if t in STOPS:save()
    a=np.stack(snapshots);v=np.stack(new)
    assert np.isfinite(a).all() and np.isfinite(v).all()
    return dict(cut=a,coef=cheap[1],second=v,dose=np.array(record),q=q,age=age,seed=seed)

def reunion(d,stops=ENDS,short=False):
    age=int(d['age'])
    base=d['cut'][-1].copy()
    base[:,:,272:]=base[0,:,272:]
    o=ARMS.index('O')
    extra=base[[o,0]].copy()
    extra[:,:,272:]=d['second'][-1]
    z=np.concatenate([base,extra])
    if short:z=z[[0,o,len(base),len(base)+1]]
    rng=np.random.default_rng([3469003,int(d['seed']),age])
    path=[]
    t=64
    for stop in stops:
        while t<stop:
            x,y=b.batch(rng,10)
            for a in z:b.step(a,b.standard(field.unpack(a[0],16,10),x,y),t+age,16)
            t+=1
        path.append(z.copy())
    return np.stack(path)
def assay(w,u,q,x):
    a,r,o=net=field.unpack(w,16,10)
    h=field.states(net,x)[0]
    past=np.maximum.accumulate(np.pad(x.clip(0),((0,0),(1,0))),1)[:,:-1].T
    target=np.maximum(x.T-past,0.)
    norm=(target**2).mean()
    drive=h[1:]/np.where(a>0,a,1)
    loss=np.mean((drive-target[...,None])**2,(0,1))/norm
    loss[a<=0]=np.inf
    t=loss.argmin() if np.isfinite(loss.min()) else -1
    l=1/(1+loss)
    z=h[1:,:,q]/u[0,q]
    v=z[:,:,0]-z[:,:,1]
    veto=a*(o[:-1].mean(0)-o[-1])
    return np.r_[t,int(t==q[0])-int(t==q[1]),l[q[0]]-l[q[1]],l[q],np.mean(v[-1]**2)/norm,np.mean(v**2)/norm,veto[q],a[q],-r.diagonal()[q],l.max(),int((a[q]>0).all()),np.sum(l>.4)]
def measure(z,u,q,x):
    v=z[...,0,:]
    out=np.stack([assay(y,u,q,x) for y in v.reshape(-1,432)]).reshape(*v.shape[:-1],16)
    labels,true=panel.choices(v,x)
    return out,(labels==true).mean(-1)

