"""Reset diagnosis, exact angular sectors and independent standard updates."""
from score import load
from study import *
import torch
from experiments.stability_check import offset,cuts
def angular(w):
    # Split on all possible changes of slope of the second hidden state, on an
    # intersection with the readout hyperplane, and on the target switch.
    z=w.reshape(-1,10);n=len(z)
    a=z[:,:2];r=z[:,2:6].reshape(-1,2,2)
    e=z[:,8:]-z[:,6:8]
    def dot(a,b):return (a*b).sum(-1)
    out=np.zeros(n)
    for sign in (1.,-1.):
        t=(r@np.maximum(a*sign,0)[:,:,None])[:,:,0]
        joint=-dot(e,t)/dot(e,a)
        u=np.arctan(np.column_stack([np.full(n,-np.inf),np.full(n,np.inf),np.full(n,sign),-t/a,joint]))
        u.sort(1)
        x=np.tan(.5*(u[:,1:]+u[:,:-1]))
        v=np.maximum(0,x[...,None]*a[:,None]+t[:,None])@e[...,None]
        wrong=(v[:,:,0]>0)!=(x<sign)
        out+=np.sum(np.diff(u)*wrong,axis=1)/(2*np.pi)
    return out.reshape(w.shape[:-1])
def rate(t):
    return .04/np.sqrt(2)*min(t/16384,1)*max(.01**(2*t/1048576),.01)
def gradient_check(u,x,eta,t):
    a=torch.tensor(u[0],requires_grad=True)
    b=torch.tensor(x)
    h=torch.relu(b[0,:,None]*a[:2])
    z=torch.relu(h@a[2:6].reshape(2,2).T+b[1,:,None]*a[:2])
    loss=torch.nn.functional.cross_entropy(z@a[6:].reshape(2,2).T,b.argmin(0))
    g=torch.autograd.grad(loss,a)[0].detach().numpy()
    m=.9*u[1]+.1*g
    v=.999*u[2]+.001*g*g
    w=u[0]*(1-.001*eta)-eta*m/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
    return np.stack([w,m,v])
def review(a,b):
    initial=a['init'][:,0]
    x=np.array([1.,-1.])
    b1=initial[:,:2];c0=initial[:,6:8]-initial[:,8:]
    v=np.maximum(b1[:,None]*x[:,None],0.)
    q=v@initial[:,2:6].reshape(-1,2,2).transpose(0,2,1)+x[:,None]*b1[:,None]
    eligible=(b1*c0>0).all(1)&(b1.prod(1)<0)&(q>0).all((1,2))
    np.testing.assert_array_equal(a['mask'],eligible)
    x=np.random.default_rng(3330101).normal(size=(2048,2))
    def logits(w):
        return np.maximum(0,(np.maximum(0,x[:,:1]*w[:2])@w[2:6].reshape(2,2).T)+x[:,1:]*w[:2])@w[6:].reshape(2,2).T
    mx=0
    for z in b['fork']:
        N,R,F,H,J,M=z
        np.testing.assert_array_equal(M[0],N[0])
        np.testing.assert_array_equal(H[1:],M[1:])
        np.testing.assert_allclose(R[0,:2],H[0,:2],rtol=1.e-14)
        np.testing.assert_allclose(np.linalg.norm(N[0]-H[0]),np.linalg.norm(N[0]-J[0]),rtol=3.e-10)
        for u in H,J:
            mx=max(mx,np.max(abs(logits(u[0])-logits(N[0]))))
            np.testing.assert_allclose(u[0]*u[1],N[0]*N[1],atol=1.e-13)
            np.testing.assert_allclose(u[0]**2*u[2],N[0]**2*N[2],atol=1.e-13)
    assert mx<1.e-10
    print('all eligible',eligible.sum(),'vs',len(eligible),'equal logit max',mx)
    x=b['state'][:,:,:,0]
    z=x[np.isfinite(x).all(-1)]
    np.testing.assert_allclose(angular(z),1.-o.solve(z)['first'],atol=1.e-15)
    print('sector partitions',len(z))
    N,R=x[:,-1,:2].transpose(1,0,2)
    scal=R[:,:2]/N[:,:2]
    pred=N.copy()
    pred[:,:2]=R[:,:2]
    pred[:,3]*=scal[:,0]/scal[:,1]
    pred[:,4]*=scal[:,1]/scal[:,0]
    pred[:,6:8]/=scal
    pred[:,8:]/=scal
    end=lambda u:np.square(u-R).sum()/np.square(N-R).sum()
    print('final fraction',1-end(pred),'fork ratios',*[end(u) for u in x[:,-1,3:].transpose(1,0,2)])
    s=cuts(x[:,:,:2])[1]
    s0=cuts(a['N_full_w'])[1]
    d=abs(s0.mean(0)/s[:,:,0].mean(0)-1).mean()
    print('bias S',d,'N-R',np.mean(s[:,:,0]-s[:,:,1],axis=0))
def replay(seed,src,truth,taps,full):
    w=next(o.checkpoints(int(seed),[AGE]))
    np.testing.assert_array_equal(src,w)
    lr=rates()
    rng=np.random.default_rng([seed,1]);start=AGE
    ids=[0,1,2]
    mx=np.zeros(4);tests=0
    for i,(end,arms,y,bad,peak,par,fork) in enumerate(evolve(seed,src,lr,taps)):
        if full:
            np.testing.assert_array_equal(y[-1],truth['state'][i,arms])
        q,S=cuts(y[:,:,0])
        x=q-[1,-1]
        speed=((x[1:]-x[:-1])**2).sum((0,2))/2048
        risk=angular(y[1:,:,0]).mean(0)
        np.testing.assert_allclose(speed,truth['small'][i,arms,1],atol=1.e-17)
        np.testing.assert_allclose(risk,truth['error'][i,arms],atol=1.e-15)
        t=start
        while t<end:
            step=min(512,end-t);batch=rng.normal(size=(step,2,1024))
            if t+step==end:
                for au,h in enumerate(arms):
                    eta=rate(end-1)
                    if end>16384 and end<=STOP:
                        if h==1:eta=rate(16384+STOP-end)
                        if h==2:eta=np.mean([rate(r) for r in range(16384,STOP)])
                    np.testing.assert_allclose(eta,lr[end-AGE-1,h],rtol=1.e-13)
                    v=gradient_check(y[-2,au],batch[-1],eta,end-1)
                    mx[:3]=np.maximum(mx[:3],np.max(abs(v-y[-1,au]),axis=1))
                    W,M,V=y[-1,au]
                    J=torch.autograd.functional.jacobian(offset,torch.tensor(W)).numpy()
                    D=1./(1.e-8+np.sqrt(V/(1.-.999**end)))
                    restore=np.linalg.eigvalsh(J@np.diag(D)@J.T)*(eta*S[-1,au]/(8*np.sqrt(np.pi)))
                    mx[3]=max(mx[3],np.max(abs(restore-truth['small'][i,h,2:])))
                    tests+=1
            t+=step
        start=end
    print('replay',seed,tests,'Adam max w m v and d',mx,flush=True)
    assert max(mx)<1.e-10
if __name__=='__main__':
    torch.set_num_threads(1)
    t=process_time()
    quick='pilot' in sys.argv
    a,b=load(BASE/'pilot' if quick else OUT)
    if not quick:review(a,b)
    for i in [0] if quick else [0,-1]:
        replay(b['seed'][i],a['init'][a['mask']][i],{k:v[i] for k,v in b.items()},a['taps'],True)
    print('CPU',process_time()-t)
