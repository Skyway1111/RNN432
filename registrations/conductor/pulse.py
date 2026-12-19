from stationary import *
from az import zoo
from torch.nn.functional import cross_entropy as ce

outdir=root.parent/'pulse'
outdir.mkdir(exist_ok=True)
AGE=4096
LEN=64
RATE=(1.,.5)
# First stream and alternative. Full batches also determine nested smaller ones.
def generator(s,i):return torch.Generator().manual_seed(s+(i+3)*1000000)
def samples(rng,n,b=4096):
    x=torch.randn(b,n,generator=rng)
    return x,x.sort(dim=1,stable=True).indices[:,-2]

def step(state,xy,dose=1.):
    if dose!=1:state[1].param_groups[0]['lr']*=dose
    zoo.update(state,*xy)

def train(s,size,source,model,age=AGE,end=LEN,check=False):
    d,n=size
    state=get_state(model,source,age)
    jobs=[(r,b,c,deepcopy(state)) for r,b,cases in ((1.,1024,'ABC'),(.5,1024,'ABC'),(1.,256,'AC'),(1.,4096,'AC')) for c in cases]
    rngs=[generator(s,i) for i in (0,1)]
    eta=response.rates(d,age,end)
    outputs=[]
    for t in range(end):
        batch=[samples(g,n) for g in rngs]
        snapshot=[]
        for r,b,c,q in jobs:
            idx=int(c=='C' or c=='B' and t==0)
            xy=tuple(x[:b] for x in batch[idx])
            if check:assert abs(q[1].param_groups[0]['lr']-eta[t])<1e-15
            step(q,xy,r)
            snapshot.append(zoo.flat(q[0]))
        w=np.stack(snapshot)
        if t==0:
            np.testing.assert_array_equal(w[1],w[2])
            np.testing.assert_array_equal(w[4],w[5])
        if check and t==0:
            for j in range(3):
                np.testing.assert_allclose(w[j+3],.5*(w[j]+source[0]),atol=1e-8,rtol=3e-7)
        outputs.append(w)
    return np.stack(outputs)

def pulse(lam,rates,age=AGE):
    # Response to unit initial difference in gradient. Return differences in position and momentum.
    u=np.zeros_like(lam)
    z=np.zeros_like(lam)
    out=[]
    for i,eta in enumerate(rates):
        u=.9*u+.1*(lam*z+float(i==0))
        z=z-eta*(u/(1-.9**(age+1+i))+.001*z)
        out.append(np.stack([z,u]))
    return np.stack(out)

def identify(s,size,v,age=AGE,k=13):
    d,n=size
    p,m,v=v
    w=field.unpack(p,d,n)
    x=panel(n,867800,k)[0]
    H,K=response.curvature(w,x)
    sc=response.scale(v,age)
    lam,Q=response.modes(H,sc)
    y=[samples(generator(s,i),n) for i in (0,1)]
    g=[rows(w,X[:1024].numpy().astype(float),z[:1024].numpy()).mean(0) for X,z in y]
    diff=sc*(g[1]-g[0])
    grad,c=stats(w,panel(n,867810,14),sc,Q)
    return lam,Q,sc,diff,grad,c,K

def forecast(s,size,state,age=AGE,end=LEN):
    lam,Q,sc,diff,grad,c,K=identify(s,size,state,age)
    d,n=size
    eta=response.rates(d,age,end)
    f=diff@Q
    alt,Qk=response.modes(K,sc)
    alt*=lam.sum()/alt.sum()
    diag=(Q*Q)@lam
    pars=[]
    for rate in RATE:
        scales=rate*eta
        def shock(l,basis):
            y=pulse(l,scales,age)[:,0]
            return (y*(diff@basis))@basis.T
        h=pulse(lam,scales,age)[:,0]
        Z=h*f
        base=Z@Q.T
        low=shock(lam*0,Q)
        uniform=shock(alt.clip(max=36/scales.max()),Qk)
        direct=shock(diag,np.eye(len(lam)))
        # unit projection if every direction shared the strongest rate
        mono=pulse(lam[:1],scales,age)[:,0]*diff
        clipped=-np.cumprod(np.concatenate([np.ones((1,len(lam))),np.maximum(0.,1-scales[1:,None]*(lam+.001))]),axis=0)*scales[0]
        stats_f=np.stack([base,low,uniform,direct,mono,(clipped*f)@Q.T])
        pars.append(stats_f)
    return dict(lam=lam,Q=Q,sc=sc,diff=diff,grad=grad,noise=c,pred=np.stack(pars),eta=eta)
def smoke():
    # constant rate impulse against the analytic solution
    beta=.9
    x=np.linspace(.04,37.,100)
    w=np.arccos((1+beta-.1*x)/(2*np.sqrt(beta)))
    a=np.arange(1,65)[:,None]
    z=beta**((a-1)/2)*np.sin(w*a)/np.sin(w)
    q=pulse(x*10000-.001,np.full(64,.0001))[:,0]
    # tiny wd means the corresponding damping coefficient differs
    assert abs(z-q/q[0]).max()<1.e-4
    for size in sizes:
        tic=process_time()
        s=865000
        state=np.load(datafile(s,size))['states'][ages.index(AGE)]
        f=forecast(s,size,state)
        print('f',size,f['pred'].shape,process_time()-tic)
        a=train(s,size,state,zoo.initialize(s,size),check=True)
        err=np.linalg.norm((a[0,1]-a[0,0])/f['sc']-f['pred'][0,0,0])/np.linalg.norm(f['pred'][0,0,0])
        print('t',size,a.shape,'first error from constant P',err,process_time()-tic)
        assert np.isfinite(a).all()
        save(outdir/f'test{s}_{size[0]}.npz',**f,a=a)
if __name__=='__main__':smoke()
