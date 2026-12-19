from pulse_choices import *
from pulse_batch import group,file
from scipy.special import owens_t
from scipy.optimize import minimize_scalar
from scipy.integrate import quad

def probability(delta,var,shared,ij):
    total=var+shared
    chance=crossing_probability(delta,total,ij)
    if np.any(shared):
        z=delta/np.sqrt(np.maximum(total,1e-24))
        corr=np.sqrt(var/np.maximum(var+2*shared,1.e-30))
        disagreement=np.where(total>1.e-24,4*owens_t(z,corr),0)
    else:disagreement=2*chance*(1-chance)
    return np.stack([chance,disagreement])
def features(f,state,size,x,r=1.,B=1024,verify=False):
    d,n=size
    p,m,v=state
    sc,lam,U=f['sc'],f['lam'].clip(0),f['Q']
    g=f['grad']
    w=field.unpack(p,d,n)
    gap,ij,J=pair_features(w,x)
    Q=(J*sc)@U
    Q2=Q**2
    u=(m*sc)@U
    eta=f['eta']*r
    h0,hg,hw=transfer_alt(lam,eta).transpose(1,0,2)
    start=h0*u+hw*((p/sc)@U)
    cov=variance(lam,eta)[times-1]
    a=f['eta'][0]*lam
    assert a.max()<38
    v=-.5*a*u
    dv=hg**2*(.5*a*lam/1024)
    mixed=v+signal(a,u,lam/1024)*(u-v)
    cut=np.where(a<.01,u,v)
    scale=(Q2.sum(1)**.5)[:,None]
    old=np.broadcast_to(gap[:,None],(len(x),len(times)))
    offset=old+Q@start.T
    mu=offset+Q@(hg*g).T
    exact=Q2@(cov*(f['noise']*1024/B)).T
    future=Q2@(cov*(lam/B)).T
    shared=Q2@dv.T
    gapv=offset+Q@(hg*v).T
    def observe(z,V=future,s=0):
        return probability(z,V,s,ij)
    guesses={
        'empirical':observe(mu,exact),
        'known':observe(mu),
        'copy':observe(offset),
        'stationary':observe(gapv,future,shared),
        'blend':observe(offset+Q@(hg*mixed).T,future,shared),
        'cut':observe(offset+Q@(hg*cut).T,future,shared),
        'no-delay':observe(offset,future,shared),
        'noise':observe(old,future,shared),
        'future':observe(old),
        'norm':observe(old,scale**2*(eta[0]/B)),
        'fixed':observe(mu,future*0),
        'copyfix':observe(offset,future*0),
        'zero':np.zeros((2,len(x),len(times))),
    }
    s0=guesses['stationary'][0]
    guesses['iid']=np.stack([s0,2*s0*(1-s0)])
    inv=np.where(scale>1e-12,1/scale.clip(1e-12),0)
    def unit(z):
        # Infinite standardized positive gap if latent features cannot move
        return np.where(scale>1e-12,z*inv,1.e10)
    active=scale>1e-12
    def masked(z):return np.where(active,z,1.e10)
    b0,bg,bw=transfer_alt(lam*0,eta).transpose(1,0,2)
    straight=old+Q@(b0*u+bg*g+bw*((p/sc)@U)).T
    ablation=dict(gap=masked(old),normfit=unit(old),copyfit=unit(offset),common=masked(mu),scaled=unit(mu),straight=unit(straight),lagfit=unit(gapv))
    if verify and r==1.:
        v1,q1,p,names=predict_choices(f,state,size,x,r,B,True)
        np.testing.assert_allclose(v1,ij)
        for j,k in enumerate(names):np.testing.assert_allclose(guesses[k][0],p[j],atol=2e-9)
    return ij,guesses,ablation
def devfeatures(s,size,x):
    f=dict(np.load(outdir/f'test{s}_{size[0]}.npz'))
    state=np.load(datafile(s,size))['states'][ages.index(AGE)]
    ij,p,ab=features(f,state,size,x,verify=True)
    q=decisions(f['a'],size,x,ij)
    return q,p,ab
def fit(q,ab):
    # Fit gap controls separately per size and time on prior starts for the binary event.
    y=q[...,0].mean(0)
    def scale(k,j):
        def err(log):
            p=ndtr(-ab[k][:,j]*np.exp(-log))
            return ((p-y[:,j])**2).mean()
        v=minimize_scalar(err,bounds=(-16,6),method='bounded')
        return np.exp(v.x)
    return {k:np.array([scale(k,j) for j in range(len(times))]) for k in ab}
def add(p,ab,coeff):
    for k,z in ab.items():
        y=ndtr(-z/coeff[k])
        p[k]=np.stack([y,2*y*(1-y)])
    return p
def score(p,q):
    exact=q[...,0].mean(0)
    whole=q[...,1].mean(0)
    other=q[0,...,0]^q[1,...,0]
    a,b=np.stack([v for v in p.values()],1)
    A=np.broadcast_to(exact.mean(0),a.shape[::2])
    D=np.broadcast_to(other.mean(0),b.shape[::2])
    brier=lambda v,k:(v**2-2*v*k+k).mean(1)
    return np.stack([a.mean(1),A,brier(a,exact),brier(a,whole),b.mean(1),D,brier(b,other)],2)
def calibrate(size):
    x=batch_panel(size,867870,2048)
    devs=[devfeatures(s,size,x) for s in cohort[:12]]
    q=np.concatenate([row[0] for row in devs],1)
    ab={k:np.concatenate([row[2][k] for row in devs]) for k in devs[0][2]}
    coeff=fit(q,ab)
    ps=[add(p,z,coeff) for a,p,z in devs]
    table=np.stack([score(p,row[0]) for p,row in zip(ps,devs)])
    print(size,'dev mean over all steps, then t4, t16, t64',flush=True)
    for k,row in zip(ps[0],table.mean(0)):
        print(k,'p mean truth brier, any brier, disagree pred vs truth brier',row.mean(0).round(6),'Brier',row[[1,3,5],2].round(6))
    save(outdir/f'fit{size[0]}.npz',**coeff)
def check():
    for a,b,c in [(.7,.3,.2),(-1.1,.7,.1),(.1,3.,4.),(0.,.001,5.),(1.2,0.,.4),(.5,.2,0.)]:
        p=probability(np.array([[a]]),np.array([[b]]),np.array([[c]]),np.array([[0,1]]))
        def f(z):
            t=ndtr((-a+z*np.sqrt(c))/np.sqrt(b+1.e-30))
            return np.exp(-z*z/2)/np.sqrt(2*np.pi)*2*t*(1-t)
        v=quad(f,-10,10,epsabs=1e-13)[0]
        np.testing.assert_allclose(p[1],v,atol=1e-12)
    print('Shared drift integral checks passed',flush=True)
def predict(s,size,dev=False):
    if dev:
        f=dict(np.load(outdir/f'test{s}_{size[0]}.npz'))
        state=np.load(datafile(s,size))['states'][ages.index(AGE)]
    else:
        f=dict(np.load(file(s,size,'model')))
        state=np.load(file(s,size,'state'))['state']
    x=batch_panel(size,867900,4096)
    cfg=dict(np.load(outdir/f'fit{size[0]}.npz'))
    ij,probs,ab=features(f,state,size,x,verify=dev)
    p=add(probs,ab,cfg)
    v=np.stack(list(p.values())).astype('f')
    assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
    if not dev:save(file(s,size,'odds'),ij=ij.astype('i1'),probs=v,methods=list(p))
    return v,ij
def run(mode):
    tic=process_time()
    if mode=='dev':
        check()
        for size in sizes[::-1]:
            calibrate(size)
            print(predict(865000,size,True)[0].shape,'CPU s',process_time()-tic,flush=True)
    elif mode=='forecast':
        for size in sizes[::-1]:
            dig=sha256()
            for s in group:
                v,ij=predict(s,size)
                dig.update(v.tobytes());dig.update(ij.tobytes())
                if not (s-group.start+1)%16:print(size,s,process_time()-tic,flush=True)
            print('sha256 odds',size,dig.hexdigest())
if __name__=='__main__':run(sys.argv[1])
