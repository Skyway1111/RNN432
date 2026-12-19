"""Parameter-specific innovation and finite-horizon Adam response at a common prefix."""
from time import process_time
import sys

from spec import *
from az import jumps,response as linear

AGES = (1024,4096,16384,65536)
HORIZONS = (1,4,16,32)
BRANCH = ('N','D','A','B','C','H','F','L','P','Q')
CONT = ('AB','CH','PQ')
SETS = ('R','O')


def members(x,coin,mask):
    # Independent CPU implementation. Coins are integers in 0..7, low bit breaks mixed colors.
    a,b=mate(x,'A'),mate(x,'B')
    yield a
    yield b
    y=np.sort(x,axis=1)
    near = (y[:,-1]-y[:,-2]<=y[:,-2]-y[:,-3])[:,None]
    c=np.where(near,a,b)
    yield c
    yield np.where(near,b,a)
    yield mate(x,'F',coin//2)
    yield mate(x,'L')
    i=x.argsort(1)[:,-2]
    j=c.argsort(1)[:,-2]
    pos=colors(np.asarray(mask))
    take = ((pos[i]+pos[j]>0)|((pos[i]+pos[j]==0)&(coin%2==0)))[:,None]
    yield np.where(take,c,x)
    yield np.where(take,x,c)


def rows(w,x):
    h,p = field.states(w,x)
    p[np.arange(len(x)),x.argsort(1)[:,-2]]-=1.
    q = jumps.rows(w,x,h,p,h[1:]>0)
    return q-q.mean(0)


def gram(w,x):
    h = np.zeros((432,432))
    for j in range(0,len(x),256):
        p,u = linear.jacobian(w,x[j:j+256])
        u -= np.einsum('mki,mk->mi',u,p)[:,None]
        u *= np.sqrt(p)[:,:,None]
        g = u.reshape(-1,432)
        h += g.T@g
    return h/len(x)


def operate(w,x,coin,mask):
    # N and D use the first row law. Other members are involutive by construction.
    g = rows(w,x)
    cov = g.T@g/len(g)
    kernels = [cov,2*cov]
    c,j=sites(w)
    groups=[slice(16,272),slice(16+c*16,32+c*16),16+c*17,16+c*16+j,slice(272,None)]
    a=(g*g).sum(0)
    rho=[]
    for z in members(x,coin,mask):
        h=rows(w,z)
        r=np.einsum('ij,ij->j',g,h)
        v=a+np.einsum('ij,ij->j',h,h)
        rho.append([2*r[k].sum()/(v[k].sum()+1e-36) for k in groups])
        h+=g
        kernels.append(.5*(h.T@h)/len(g))
    return np.stack(kernels),np.array(rho)


def pulse_energy(vals,age):
    # Rows index the time of the random impulse. All earlier responses propagate together.
    eta = linear.rates(16,age,HORIZONS[-1])
    x = np.zeros((len(eta),len(vals)))
    u = np.zeros_like(x)
    out=[]
    for j,lr in enumerate(eta,1):
        u=.9*u+.1*vals*x
        u[j-1]+=.1
        x=(1-.001*lr)*x-lr/(1-.9**(age+j))*u
        if j in HORIZONS:out.append(x[:j].T@x[:j])
    return out


def project(kernels,H,state,age):
    s=linear.scale(state[2],age)
    vals,basis=linear.modes(H,s)
    b=s[:,None]*basis
    coeff=b.T@kernels@b
    energy=pulse_energy(vals,age)
    full=np.stack([np.einsum('nik,ik->ni',b@(coeff*t),b)/1024 for t in energy])
    cheap=np.stack([coeff.diagonal(axis1=1,axis2=2)@((b*b)*t.diagonal()).T/1024 for t in energy])
    lr=linear.rates(16,age,1)[0]
    base=(s*s*lr*.1/(1-.9**(age+1)))**2
    direct=base*kernels.diagonal(axis1=1,axis2=2)/1024
    check=np.linalg.norm(direct-full[0])/np.linalg.norm(direct)
    assert check<1.e-9 and np.isfinite(full).all() and np.min(full)>-1e-12
    return dict(full=full,cheap=cheap,check=check,stiff=lr*vals[0])


def compute(state,age,mask,seed,n=8192,nh=2048):
    rng=np.random.default_rng(seed)
    w=unpack(state[0])
    x=rng.normal(size=(n,10))
    kernels,rho=operate(w,x,rng.integers(8,size=n),mask)
    H=gram(w,rng.normal(size=(nh,10)))
    q=project(kernels,H,state.astype(float),age)
    return dict(**q,rho=rho,diag=kernels.diagonal(axis1=1,axis2=2).copy())


def summarize(q):
    print('stiff',q['stiff'],'first direct mismatch',q['check'],'rhoR',q['rho'][:,0].round(4))
    for a,b in CONT:
        k = [BRANCH.index(a),BRANCH.index(b)]
        y = q['full'][:,k,16:272]
        u = (y[:,0]-y[:,1])/(y[:,0]+y[:,1]+.02*y.sum(1).mean(1,keepdims=True))
        print(a+b,'site diff mean std neg pct and RMS to +1 by horizon',
              np.round(np.stack([u.mean(1),u.std(1),(u<0).mean(1),np.sqrt(((u-u[0])**2).mean(1))]).T,4))


def dev():
    d=load(CACHE/'dev32_65536.npz')
    for t,k in zip(AGES,[1,2,4,5]):
        begin=process_time()
        q=compute(d['snap'][0,0,k],t,masks(DEV+787,1)[0],[DEV+806,t])
        print('age, CPU',t,process_time()-begin)
        summarize(q)


if __name__=='__main__' and sys.argv[1]=='dev': dev()


def prefixes():
    from cohort import LOCAL,MAIN,GROUP,MARKS,file
    rows,group = [],[]
    for i in range(0,128,GROUP):
        d=load(file('main',i))
        assert tuple(d['arms'])==MAIN
        rows.append(d['snap'][:,MAIN.index('N')][:,[MARKS.index(a) for a in LOCAL]])
        group.append(d['mask'])
    put(ROOT/'prefix.npz',state=np.concatenate(rows),mask=np.concatenate(group),ages=LOCAL)


def scores(f,state,mask,angles=AGES):
    curves=[]
    for j,age in enumerate(angles):
        q=compute(state[j],age,mask,[f,age])
        curves.append(q)
    return {k:np.stack([r[k] for r in curves]).astype('f') for k in curves[0]}


def save_results(name,rows):
    put(ROOT/(name+'.npz'),ages=AGES,horizons=HORIZONS,arms=np.array(BRANCH),
        **{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def forecast():
    d=load(ROOT/'prefix.npz')
    rows=[]
    for i,(z,m) in enumerate(zip(d['state'],d['mask'])):
        rows.append(scores(PROBE+1400+i,z,m))
        if (i+1)%16==0: print('local blind',i+1,'CPU',round(process_time(),2))
    save_results('local_pred',rows)


def follow(d,nrep,seed,dev=False):
    from train import Chain,monotonic,resources
    import torch as th
    tr=Chain(nrep,BRANCH)
    start=monotonic()
    out=[]
    for i,(states,mask) in enumerate(zip(d['state'],d['mask'])):
        trials=[]
        for j,(z,t) in enumerate(zip(states,AGES)):
            source=np.repeat(z[None],nrep,0)
            tr.start(source,t,seed+len(AGES)*i+j,np.full(nrep,mask))
            v,w,x=[],[],[]
            last=0
            for end in HORIZONS:
                tr.advance(end-last)
                # Central second moment across independent worlds at this prefix.
                y=tr.w.double()-th.as_tensor(z[0],device='cuda')
                v.append(th.var(y,dim=0).float())
                w.append(y.mean(0).float())
                x.append(tr.x[:,0,0,0].clone())
                last=end
            def take(q):return th.stack(q).cpu().numpy()
            draws=take(x)
            assert np.isfinite(draws).all()
            trials.append(dict(var=take(v),move=take(w),draw=draws))
        out.append({k:np.stack([r[k] for r in trials]) for k in trials[0]})
        if (i+1)%8==0 or dev:print('local forks',nrep,i+1,'seconds',round(monotonic()-start,3))
    resources()
    return out


def local_dev():
    d=load(CACHE/'dev32_65536.npz')
    states=d['snap'][:8,0][:,[1,2,4,5]]
    group=masks(DEV+787,len(states))
    rows=follow(dict(state=states,mask=group),512,DEV+1780,True)
    put(CACHE/'local_trial.npz',**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def local_dev_pred():
    d=load(CACHE/'dev32_65536.npz')
    states=d['snap'][:8,0][:,[1,2,4,5]]
    rows=[scores(DEV+820+i,z,m) for i,(z,m) in enumerate(zip(states,masks(DEV+787,len(states))))]
    put(CACHE/'local_fore.npz',**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def held(repeat):
    d=load(ROOT/'prefix.npz')
    n = 32 if repeat else 128
    rows=follow(dict(state=d['state'][:n],mask=d['mask'][:n]),512,2335500 if repeat else TRAIN+1000)
    save_results('local_repeat' if repeat else 'local_obs',rows)


if __name__=='__main__' and sys.argv[1]!='dev':
    name=sys.argv[1]
    dict(cut=prefixes,predict=forecast,pilot=local_dev,blind=local_dev_pred,
         observe=lambda:held(False),repeat=lambda:held(True))[name]()
