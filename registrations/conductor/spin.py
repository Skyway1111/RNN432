from position_rotate import *
from scipy.special import erf
from collections import defaultdict

stages=(1,16,64)
arms=edits+('halfDown','halfUp','shamHalfDown','shamHalfUp')
testgroup=range(868000,868064)

def target(s):
    b=setup(s)[0]
    c=b[-1]
    tr=(1+b[1:4,:,None]*c[None,None,:])/10
    np.testing.assert_allclose(tr.sum(1),1.)
    np.testing.assert_allclose(tr.sum(2),1.)
    np.testing.assert_allclose((tr.transpose(0,2,1)@tr),np.broadcast_to((1+c[:,None]*c[None,:])/10,tr.shape))
    return b,c,tr

def bodies_train(job,check=False):
    s,net=job
    b,c,tr=target(s)
    # coded uses exact y for arm zero
    init=coded(job,np.concatenate([np.eye(10)[None],tr]),stops=(512,1024),verify=check)
    return init

def turn_body(p,rng):
    edited,diag=edit(p,rng,True)
    a,r,o=field.unpack(p,16,10)
    z,i,C=projections(r)
    altered=edited[1:3,16:272]-p[16:272]
    # equal absolute weights in half-angle sign-conjugate controls
    signs=rng.choice([-1.,1.],len(a))
    mat=[]
    for delta in (-turn/2,turn/2):
        M=2*((np.exp(1j*delta)-1)*C).real
        mat.append(M)
    extras=[field.pack((a,r+u,o)) for u in [*mat,*[u*signs[:,None]*signs for u in mat]]]
    return np.vstack([edited,*extras]),diag
def turn_all(s,body):
    rng=np.random.default_rng(9800000+s)
    return tuple(map(np.stack,zip(*(turn_body(v,rng) for v in body))))

@t.no_grad()
def correlate(w,linear=False):
    original=w.shape[:-1]
    a=t.from_numpy(w.reshape(-1,432))
    m,S,C,D,o=state(a,16,10,order=2)
    _,_,alpha,beta=field.terms(10)
    y=alpha*C
    c=y+beta*(12/11)*D
    return [v.numpy().reshape(*original,10,16) for v in (c,y)]
def initial_paths(group):
    init=np.stack([zoo.flat(zoo.initialize(s)) for s in group])
    tc=np.concatenate([target(s)[2] for s in group])
    v=simulate(np.repeat(init,3,axis=0),(16,10),(512,1024),16,teacher=t.from_numpy(tc),**modes['soft'])
    return v.reshape(len(group),3,2,432)

def recover(v,x0=1024,block=1):
    # from erased readout, reset moments, natural rate age
    rows=v.shape[:-1]
    theta=v.reshape(-1,432).astype('f').astype(float)
    theta[:,272:]=0
    rate=rates(16,x0,stages[-1])
    m=u=0
    res=[]
    for j in range(stages[-1]):
        memo=[]
        g=descent(theta,(16,10),order=2,history=memo)
        extra=covariance(t.from_numpy(theta),16,10,memo)
        m=.9*m+.1*g;u=.999*u+.001*(g*g+extra)
        theta=theta*(1-.001*rate[j])+rate[j]*(m/(1-.9**(j+1)))/(np.sqrt(u/(1-.999**(j+1)))+1e-8)
        if j+1 in stages:res.append(theta.copy())
    return np.stack(res,axis=1).reshape(*rows,len(stages),432)

def repeat_job(job,v,alt=False,verify=False):
    s,model=job
    # second seed creates independent new Torch stream, same starting weights
    return reset((s+1000000*alt,model),v,verify,stops=stages)
def phase_forecast(v,c):
    m,q=correlate(v)
    o=v[...,272:].reshape(*v.shape[:-1],10,16)
    V=np.einsum('i,abij->abj',c,o)
    return np.stack([np.einsum('abij,abj->abi',z,V) for z in [m,q]],axis=2)
def design_turn(s,body):
    b,c,_=target(s)
    v,dg=turn_all(s,body)
    pred=np.stack([[np.stack(factors(field.unpack(z,16,10))) for z in u] for u in v])
    gains=phase_forecast(v,c)
    return dict(v=v,diagnostic=dg,hidden=pred,score=gains,new=recover(v))
def partition_score(values):
    out=np.full(values.shape,-1.)
    np.put_along_axis(out,values.argsort(axis=-1,kind='stable')[...,-5:],1.,axis=-1)
    return out
def sample_pre(q,x,y,c,b):
    w=field.unpack(q,16,10)
    m,h=masks(w,x)
    hc=h-h.mean(0)
    S=shape(x.T@hc/len(h),hc.std(0))[0]
    z=h@w.Wo.T
    f=z@c
    guess=z.argmax(1)
    s=np.sign(f)
    def byclass(a):
        return np.bincount(y,weights=a,minlength=10)/len(y)
    return np.stack([byclass(f),byclass(s),byclass(c[guess]),byclass(np.ones(len(x)))]),S,guess
def sample_new(q,x):
    w=field.unpack(q,16,10)
    return (masks(w,x)[1]@w.Wo.T).argmax(1)
def evaluate(s,proposal,r,r2,x):
    y=x.argsort(1)[:,-2]
    b,c,tr=target(s)
    v=proposal['v']
    rows=v.shape[:2]
    z,rho,win=map(np.stack,zip(*(sample_pre(p,x,y,c,b) for p in v.reshape(-1,432))))
    z=z.reshape(*rows,4,10)
    rho=rho.reshape(*rows,5)
    win=win.reshape(*rows,-1)
    # trajectories from the true continuation, independent continuation, and derived native forecast
    allchoices=[]
    for a in (r,r2,proposal['new']):
        out=np.stack([sample_new(p,x) for p in a.reshape(-1,432)]).reshape(*a.shape[:-1],-1)
        allchoices.append(out.astype(np.int8))
    return dict(z=z,rho=rho,win=win.astype(np.int8),choices=np.stack(allchoices))
def pilot(s):
    tick=process_time()
    job=prepare(s)
    body=bodies_train(job,True)
    pred=design_turn(s,body[1:,1])
    a=repeat_job(job,pred['v'],verify=True)
    b=repeat_job(job,pred['v'],alt=True)
    facts=evaluate(s,pred,a,b,panelset(866641)[:2048])
    print(s,process_time()-tick,'checks passed',pred['score'].shape,a.shape,facts['choices'].shape,flush=True)
    return dict(**facts,**pred,body=body,a=a,b=b)
if __name__=='__main__':
    for s in (dev[:1] if 'smoke' in sys.argv else dev):
        path=rot/f'spin-{s}.npz'
        if not path.exists():
            output(path,**pilot(s))
