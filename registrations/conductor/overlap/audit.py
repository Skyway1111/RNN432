"""Re-execute treatment with independent automatic differentiation and exact sectors."""
from pressure import *
from score import endpoints, mass
from measure import directions
from two_gate_check import cross
from az import response
from scipy.integrate import quad
from scipy.special import expit
import torch
from torch.nn.functional import cross_entropy

def losses(w,x):
    a=w[:,:2]; r=w[:,2:6].reshape(-1,2,2);o=w[:,6:].reshape(-1,2,2)
    h=torch.relu(x[0,:,None]*a[:,None])
    h=torch.relu(x[1,:,None]*a[:,None]+h@r.transpose(1,2))
    f=h@o.transpose(1,2)
    lab=(x[0]>x[1]).long().repeat(len(w))
    return cross_entropy(f.reshape(-1,2),lab,reduction='none').reshape(len(w),-1)

def dot(x,y):
    return (x*y).sum(1,keepdims=True)
def projected(x,v):
    return dot(x,v)*v/dot(v,v)

def torchstep(s,age,mat,limit):
    w,m,v=s.transpose(0,1)
    a=w.detach().requires_grad_(True)
    el=losses(a,mat)
    modes=torch.arange(len(a))%12
    f=el.mean(1)
    g=torch.autograd.grad(f.sum(),a,retain_graph=True)[0]
    masks=torch.stack([(mat**2).sum(0)<CUTS[0],abs(mat[0]-mat[1])<CUTS[1],torch.arange(1024)<limit])
    part=(el.reshape(-1,12,1024)[:,9:]*masks).sum()/1024
    loc=torch.autograd.grad(part,a)[0]
    R=lambda x:x[:,2:6].reshape(-1,2,2)
    # derivative of T from the two normalized margins, without dropping sender factor
    T=1/(abs(a[:,8:]-a[:,6:8])[:,:,None]*abs(a[:,:2])[:,None,:])
    T=T.detach()
    gg=g.clone()
    P=projected(R(g),T)
    invert=R(g)-2*P
    other=2*projected(invert,R(g))-invert
    for z in (other,invert):
        torch.testing.assert_close(dot(z,z),dot(R(g),R(g)),atol=2e-13,rtol=2e-12)
        torch.testing.assert_close(dot(z-R(g),z-R(g)),4*dot(P,P),atol=2e-13,rtol=2e-12)
    for k,move in [(1,-P),(2,-2*P),(3,P),(4,-P),(5,-P),(8,other-R(g))]:
        R(gg)[k::12]+=move[k::12]
    R(gg).sub_(projected(R(loc),T))
    gm=gg.clone();gv=gg.clone()
    gm[5::12]=g[5::12];gv[4::12]=g[4::12]
    lr=float(response.rates(2,age,1)[0])
    m.lerp_(gm,.1)
    v.mul_(.999).addcmul_(gv,gv,value=.001)
    step=(lr*m/(1-.9**(age+1)))/(torch.sqrt(v/(1-.999**(age+1)))+1e-8)
    for k in (6,7):
        z=R(step)[k::12]
        z.sub_(projected(z,T[k::12])*(k-5))
    w.mul_(1-.001*lr).sub_(step)

def local(s,j,row,n):
    state=np.repeat(row['state'][None],36,0)
    state[:,0]=row['weights'].repeat(12,0)
    a=torch.from_numpy(state.copy())
    rng=np.random.default_rng([s,1+j]); r=np.random.default_rng([s,4+j])
    data=rng.normal(size=(n,2,1024));limit=r.binomial(1024,.01,n)
    worst=np.zeros(3);drift=[];modes=np.tile(np.arange(12),3)
    for k in range(n):
        reset=torch.from_numpy(state.copy())
        for z in (a,reset):
            torchstep(z,AGES[j]+k,torch.from_numpy(data[k]),limit[k])
        advance(AGES[j]+k,state,modes,data[k:k+1],limit[k:k+1])
        worst=np.maximum(worst,abs(state-reset.numpy()).max((0,2)))
        drift.append(abs(state-a.numpy()).max((1,2)))
    assert max(worst)<5.e-13,worst
    dd=np.array(drift)
    print('replay',s,AGES[j],'one step',worst,'free 1 8 16 32 64',dd[[0,7,15,31,63]].max(1),
          'arms growing beyond 1e-10',np.nonzero(dd.max(0)>1.e-10)[0])
    return worst

def direct(w,sign,x):
    A=torch.from_numpy(w[None]).requires_grad_()
    X=torch.from_numpy(x)
    g=torch.autograd.grad(losses(A,X).mean(),A)[0][0].numpy()
    T,i=directions(w)
    d=np.zeros_like(T)
    h=i[sign]
    d[:,h]=T[:,h]
    v=np.r_[0,0,d.ravel(),0,0,0,0]
    value=-v@g
    h=1.e-5
    def loss(shift):
        return losses(torch.from_numpy((w+shift*v)[None]),X).mean().item()
    fd=(loss(-h)-loss(h))/(2*h)
    if abs(fd-value)>2.e-10:raise ArithmeticError((value,fd))
    return abs(fd-value)

def integ(A,B,l,h):
    # Direct angular integral. In each sector the margin is linear in physical radius.
    def ray(theta):
        x=np.cos(theta);y=np.sin(theta)
        mag=abs(B*max(0.,h*x-y)-A*max(0.,y-l*x))
        z=quad(lambda r:r*r*expit(-r*mag)*np.exp(-r*r/2),0.,min(12.,60./mag),epsabs=1.e-17)[0]
        return z*x/(2*np.pi)
    return sum(quad(ray,x,y,epsabs=1.e-14,epsrel=1.e-10)[0] for x,y in
               [(-np.pi/2,np.arctan(l)),(np.arctan(h),np.pi/2)])

def verify(test):
    tic=process_time();errors=[];qs=[];sweep=[];grad=[]
    cases=[885800] if test else HOLD
    for j,age in enumerate(AGES):
        pref=[(s,values(prefix(s)[j],j) if test else read(s,j,'pre')) for s in cases]
        ok=[(s,p) for s,p in pref if p['valid']]
        for idx,(s,p) in enumerate(ok):
            if idx in [0,len(ok)//2,len(ok)-1]:
                stock=tiny.train(tiny.initial(s),[s,0],age)[-1,0]
                np.testing.assert_allclose(p['state'][0],stock,rtol=1.e-11,atol=1.e-11)
                errors.append(local(s,j,p,64))
                raw=treat(p,j,s) if test else read(s,j,'post')
                for i in (0,1,2):
                    n=4096
                    state=p['state'][None].copy();state[0,0]=p['weights'][i]
                    rng=np.random.default_rng([s,j+1])
                    for t in range(0,4096,512):
                        out=np.empty((512,1,10))
                        tiny._kernel()(t+age,512,1,rng.normal(size=(512,2,1024)),state,out,np.zeros((1,2),np.int32))
                        for q,tap in enumerate(TAPS):
                            if t<tap<=t+512:
                                np.testing.assert_allclose(raw['weights'][q,i,0],out[tap-t-1,0],atol=1.e-10,rtol=1.e-10)
                sweep.append(cross(np.concatenate([p['weights'],raw['weights'].reshape(-1,10)])))
                direct_random=np.random.default_rng([s,3]).normal(size=(2,1024))
                for k,(_,a,b,l,h) in enumerate(parameters(p['state'][0])):
                    iv=integ(a,b,l,h)
                    qs.append(abs(iv/p['probe'][k,2]-1))
                    grad.append(direct(p['state'][0],k,direct_random))
        if not test:
            # Cross-check population means and one-sided error for every eligible column.
            for s,p in ok:
                for k,(_,a,b,l,h) in enumerate(parameters(p['state'][0])):
                    iv=integ(a,b,l,h)
                    qs.append(abs(iv/p['probe'][k,2]-1))
    print('cases',len(errors),'64-step Torch W,m,v',np.max(errors,0),'angular masses',max(sweep),
          'quadrature relative',len(qs),max(qs),'FD',max(grad),'cpu',process_time()-tic)
if __name__=='__main__':verify(sys.argv[1]=='dev')
