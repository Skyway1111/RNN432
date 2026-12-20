"""D is the minimum exponential gap. The other nine inputs are independent normal scores."""
from pathlib import Path
import numpy as np
import itertools,sys,time,hashlib
from scipy.special import ndtri,ndtr,betaincinv
from expnormal import win,piece
from az import model,field
DIR=Path(__file__).parent
RANKS=np.array([[*p,*sorted(set(range(10))-set(p))] for p in itertools.permutations(range(10),3)])
GRID=np.tile(RANKS,(2,1))
A,S,T=GRID[:,:3].T
LO=GRID[:,3:]
UP=np.arange(len(GRID))>=720
OTHER=np.where(UP,A,T)
I=np.arange(len(A))
DAYS=np.array([0.,.07,.24,.67,1.5])
def density(x):return np.exp(-x*x/2)/np.sqrt(2*np.pi)
def reduce(x):return x[:720].mean(0)*2/3+x[720:].mean(0)/3
def physical(z,d):
    u=betaincinv(8,3,ndtr(z[:,0]))
    E=-np.log(ndtr(-z[:,1]))/(1+UP)
    x=np.zeros((len(I),10))
    x[I,T]=ndtri(u)
    x[I,S]=-ndtri((1-u)*np.exp(-d-UP*E))
    x[I,A]=-ndtri((1-u)*np.exp(-2*d-E))
    x[I[:,None],LO]=ndtri(ndtr(z[:,2:])*u[:,None])
    return x

def grad(x,z):
    o=x[I[:,None],GRID]
    u=ndtr(o[:,2])
    mass=ndtr(-o[:,:3])
    dx=mass/density(o[:,:3])
    lower=ndtr(z[:,2:])/density(o[:,3:])
    du=density(z[:,0])/(360*u**7*(1-u)**2)
    de=density(z[:,1])/ndtr(-z[:,1])/(1+UP)
    v=np.zeros((len(I),10,10))
    v[I[:,None],GRID[:,:3],0]=dx*du[:,None]/(1-u[:,None])
    v[I[:,None],LO,0]=lower*du[:,None]
    v[I,A,1]=dx[:,0]*de
    v[I,S,1]=dx[:,1]*de*UP
    v[I[:,None],LO,np.arange(2,9)]=density(z[:,2:])*u[:,None]/density(o[:,3:])
    v[I,A,9]=dx[:,0]*2
    v[I,S,9]=dx[:,1]
    return v

def reverse(w,x):
    wi,r,wo=w
    h,_=field.states(w,x)
    scores=h[-1]@wo.T
    copy=scores.copy(); copy[I,S]=-np.inf
    rivals=np.stack([OTHER,copy.argmax(1)],axis=-1)
    a=scores[I,S,None]-scores[I[:,None],rivals]
    g=wo[S,None,:]-wo[rivals]
    adj=np.empty((len(I),2,10))
    for t in range(9,-1,-1):
        g*=h[t+1,:,None,:]>0
        adj[:,:,t]=g@wi
        if t:g=g@r
    return a,adj,rivals

def local(w,z,d):
    x=physical(z,d)
    a,g,ids=reverse(w,x)
    j=grad(x,z)
    jac=g@j
    return a,jac,ids

def directions():
    for j,name in enumerate(model.NAMES):
        w=field.pack(model.load(name)).astype(float)
        e=np.random.default_rng(5690000+j).normal(size=432)
        yield name,np.stack([w+s*e for s in [0.,.002,.004]])

def evaluate(w,z=None):
    if z is None:z=np.zeros((len(I),9))
    a,j,ids=(np.array(x) for x in zip(*[local(w,z,d) for d in DAYS]))
    norm=lambda x:np.linalg.norm(x,axis=-1)
    sig=np.stack([j[...,0]*0,norm(j[...,2:9]),norm(j[...,:2]),norm(j[...,:9])],axis=-1)
    preds=[]
    for typ in ('tangent','first','second','all'):
        if typ!='all':
            k=1 if typ=='first' else 2
            b=j[0,...,9] if typ=='tangent' else (a[k]-a[0])/DAYS[k]
            p=win(a[0,:,:,None],b[:,:,None],sig[0])
        else:
            p=np.zeros_like(sig[0])
            for k,(d,e) in enumerate(zip(DAYS,DAYS[1:])):
                b=(a[k+1]-a[k])/(e-d)
                p+=piece(a[k,:,:,None],b[:,:,None],.5*(sig[k]+sig[k+1]),d,e)
            p+=piece(a[-1,:,:,None],0.,sig[-1],DAYS[-1],np.inf)
        assert p.min()>-1e-12 and p.max()<1+1e-12
        preds.append(p)
    return np.array(preds).transpose(1,0,2,3),a,j,ids

def check():
    z=np.random.default_rng(5698880).normal(size=(len(I),9))
    d=.16;x=physical(z,d);v=grad(x,z)
    assert np.all(np.argsort(x,axis=1)[:,-1:-4:-1]==GRID[:,:3])
    for i in range(10):
        r=np.zeros_like(z);eps=1e-6
        if i<9:r[:,i]=eps
        q=eps*(i==9)
        diff=(physical(z+r,d+q)-physical(z-r,d-q))/(2*eps)
        np.testing.assert_allclose(diff,v[:,:,i],atol=2.e-6,rtol=2.e-6)
    w=model.load(model.NAMES[0]);a,g,idx=reverse(w,x)
    np.testing.assert_allclose((g*x[:,None,:]).sum(-1),a,atol=1.e-9,rtol=1.e-10)
    import torch
    t=torch.from_numpy(x).requires_grad_(True)
    u=model.logits([w],t[None])[0]
    for k in range(2):
        f=u[I,S]-u[I,idx[:,k]]
        q=torch.autograd.grad(f.sum(),t,retain_graph=k==0)[0].numpy()
        np.testing.assert_allclose(q,g[:,k],atol=2.e-10,rtol=1.e-10)
    print('finite differences, ranking, positive homogeneity, reverse vs PyTorch OK')
    print(reduce(evaluate(w)[0]))
def forecast():
    for m,ws in directions():
        c=time.process_time()
        pred=[evaluate(field.unpack(w,16,10)) for w in ws]
        with (DIR/f'f-{m}.npz').open('xb') as f:
            np.savez_compressed(f,w=ws,p=[reduce(p[0]) for p in pred],cells=[p[0] for p in pred],a=[p[1] for p in pred],j=[p[2] for p in pred],ids=[p[3] for p in pred])
        print(m,hashlib.sha256((DIR/f'f-{m}.npz').read_bytes()).hexdigest(),time.process_time()-c,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    if sys.argv[1]=='forecast':forecast()
