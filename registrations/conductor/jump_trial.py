from jump_start import *
doses=(1.,.25,.0625,.015625)
jobs=('N','F','P','L','T','U','K','B','J','V','S','R')
def old(s,z):return np.load(datafile(s,z))['states'][ages.index(AGE)]
def update(q,g,eta,k):
    w,m,v=q
    m=.9*m+.1*g;v=.999*v+.001*g**2
    return np.stack([w*(1-.001*eta)-eta*m/(1-.9**k)/(np.sqrt(v/(1-.999**k))+1.e-8),m,v])
def mean_grad(w,x,h,adj,mask):
    a,r,o=w
    # Sum contributions of all uses of the same parameters.
    dh=adj@o
    inp=np.zeros_like(a);rec=np.zeros_like(r)
    for t in reversed(range(len(o))):
        dh*=mask[t]
        inp+=x[:,t]@dh
        if t:
            rec+=dh.T@h[t]
            dh=dh@r
    return field.pack([inp,rec,adj.T@h[-1]])/len(x)
def batch(n,rng,b=1024):
    x=rng.standard_normal((b,n))
    return x,x.argsort(axis=1,kind='stable')[:,-2]
def forward(w,xy):
    x,y=xy;h,p=field.states(w,x)
    p[np.arange(len(y)),y]-=1.
    return h,p,h[1:]>0
def initial(q,z,s):
    w=field.unpack(q[0],*z)
    g=[]
    for i in (3,4):
        xy=batch(z[1],np.random.default_rng(s+i*1000000))
        g.append(mean_grad(w,xy[0],*forward(w,xy)))
    return np.stack(g)
def start(q,z,s):
    g,h=initial(q,z,s)
    eta=response.rates(z[0],AGE,LEN)
    a=update(q,g,eta[0],AGE+1)
    bs=np.stack([update(q,g+u*(h-g),eta[0],AGE+1) for u in doses])
    return a,bs,eta
def areas(q,z,s,k=11):
    d,n=z
    a,b,eta=start(q,z,s)
    sc=response.scale(q[2],AGE)
    w=field.unpack(a[0],d,n)
    H=response.curvature(field.unpack(q[0],d,n),panel(n,871400,12)[0])[0]
    lam,Q=response.modes(H,sc)
    # forecast from actual two post-shock moments and weights, no further data
    b0=b[0]
    m=(b0[1]-a[1])*sc@Q
    dx=(b0[0]-a[0])/sc@Q
    traj=[dx]
    for i,e in enumerate(eta[1:],2):
        m=.9*m+.1*lam*dx
        dx=(1-.001*e)*dx-e*m/(1-.9**(AGE+i))
        traj.append(dx)
    pred=(np.stack(traj)@Q.T)*sc
    d0=b0[0]-a[0]
    # predicted site effects at onset and at +4, +8, +16, +32 and +64, frozen state
    v=surface(w,panel(n,871500,k)[0],pred[[0,3,7,15,31,63]],sc)
    np.testing.assert_allclose(d0,pred[0],atol=1e-14)
    return dict(v=v,pred=pred,sc=sc,H=H)
def masks(v,s):
    n,_,d,_=v.shape
    k=max(1,d*n//16)
    def largest(x):
        b=np.zeros((n,d),bool)
        b.ravel()[np.argsort(-x.ravel(),kind='stable')[:k]]=True
        return b
    score=v.sum(1)
    late=np.zeros((n,d),bool);late[-1]=True
    # same count, largest density and displacement, no adjoint
    tar=largest(score[:,:,3])
    rng=np.random.default_rng(s+9000000)
    return dict(L=late,T=tar,U=largest(score[:,:,0]),K=largest(score[:,:,2]),
                S=largest(score[:,:,1]),R=np.stack([rng.permutation(r) for r in tar]))
def split_j(w,x,h,p,f,f0,v=None):
    # mean per-row contribution of enabling the new derivative masks minus inherited
    idx=np.flatnonzero((f!=f0).any((0,2)))
    if not len(idx):return np.zeros(sum(x.size for x in w))
    adj=p[idx] if v is None else p[idx]*v[idx,None]
    a=mean_grad(w,x[idx],h[:,idx],adj,f[:,idx])
    b=mean_grad(w,x[idx],h[:,idx],adj,f0[:,idx])
    return (a-b)*(len(idx)/len(x))
def multiple(q,z,s,area,arms=jobs,end=LEN,alpha=0,r=0):
    d,n=z
    init,bs,eta=start(q,z,s)
    # same suffix after the isolated first displacement
    rng=np.random.default_rng(s+5000000+r*10000000)
    alt=np.random.default_rng(s+6000000+r*10000000)
    jit=np.random.default_rng(s+7000000+r*10000000)
    vs=bs[alpha]
    traj=np.zeros((end,len(arms)+1,len(q[0])))
    traj[0,0]=init[0];traj[0,1:]=vs[0]
    states=[vs for _ in arms]
    choices=masks(area['v'],s)
    for i,e in enumerate(eta[1:end],start=1):
        xy=batch(n,rng);x,y=xy
        base=field.unpack(init[0],*z)
        H,P,F=forward(base,xy)
        g=mean_grad(base,x,H,P,F)
        init=update(init,g,e,AGE+1+i)
        traj[i,0]=init[0]
        for j,(st,t) in enumerate(zip(states,arms)):
            w=field.unpack(st[0],*z)
            h,p,f=forward(w,xy)
            if t=='P':
                g=mean_grad(base,x,H,p,F)
            elif t=='N':
                g=mean_grad(w,x,h,p,f)
            elif t in choices:
                g=mean_grad(w,x,h,p,np.where(choices[t][:,None],F,f))
            elif t in ('F','B'):
                g=mean_grad(w,x,h,p,F)
                if t=='B':
                    g+=.25*split_j(w,x,h,p,f,F)
                    xy2=batch(n,alt,3*len(x))
                    h2,p2,f2=forward(w,xy2)
                    F2=field.states(base,xy2[0])[0][1:]>0
                    g+=.75*split_j(w,xy2[0],h2,p2,f2,F2)
            elif t in ('J','V'):
                g=mean_grad(w,x,h,p,f)
                signs=2*jit.integers(2,size=len(x))-1
                shock=split_j(w,x,h,p,f,F,signs)
                g+=shock if t=='J' else shock*(2*jit.integers(2,size=len(g))-1)
            else:raise ValueError(t)
            a=states[j]=update(st,g,e,AGE+1+i)
            traj[i,j+1]=a[0]
    return traj
def summarize(a,area,z):
    dx=a[:,1:]-a[:,0,None]
    pred=area['pred'][:,None]
    sc=area['sc']
    H=area['H']
    def met(x):
        return np.stack([np.sum((x/sc)**2,axis=-1),np.sum((x@H)*x,axis=-1)],axis=-1)
    return np.stack([met(dx),met(dx-pred),met(pred+dx*0)],axis=-2)
def dev(s,z):
    tic=process_time()
    q=old(s,z)
    area=areas(q,z,s)
    print('forecast',s,z,process_time()-tic,area['v'][:,0].sum((0,1)),flush=True)
    results=[]
    for j,u in enumerate(doses):
        a=multiple(q,z,s,area,alpha=j)
        res=summarize(a,{**area,'pred':area['pred']*u},z)
        results.append(res)
    data=np.stack(results)
    print('done',s,z,process_time()-tic,flush=True)
    save(target(s,z,'dev'),data=data,**area)
def report(g,z):
    a=np.stack([np.load(target(s,z,'dev'))['data'] for s in g]).mean(0)
    print('size',z,'arms',*jobs)
    for ix in (slice(1,16),slice(16,64)):
        base=a[:,ix].mean(1)
        for k in (0,1):
            print('weight' if k==0 else 'loss',ix)
            for j,u in enumerate(doses):
                v=base[j,:,:,k]
                print(u,'scale',np.round(v[:,0]/v[:,2],3),'err',np.round(v[:,1]/v[:,2],3))
if __name__=='__main__':
    g=range(865000,865000+int(sys.argv[2]))
    for z in sizes[::-1]:
        if sys.argv[1]=='dev':
            for s in g:
                if not target(s,z,'dev').exists():dev(s,z)
        report(g,z)
