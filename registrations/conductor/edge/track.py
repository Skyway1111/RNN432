import numpy as np
from az import centers as c,overlap as o,response
from az.native import kernel,F64,I32,INT
from experiments.gate_noise import policy
from pathlib import Path
import sys
ROOT=Path(__file__).parent
AGE=8192
def trace(st,opt,seed,T=6144,age=AGE,packs=1):
    v,w=c.nodes(32);rule=np.r_[.5*v*v,4*np.pi*w*v]
    fn=kernel(__file__,'trace',(INT,INT,INT,INT,F64,F64,F64,F64,F64,F64,I32),*o.FLAGS)
    n=len(opt)
    s=st.copy(order='C')
    opt=np.ascontiguousarray(opt,float)
    bad=np.zeros(n,np.int32)
    std=np.sqrt(s[:,2]/(1-.999**age))
    a=np.empty((T+1,n,3,10))
    a[0]=s
    rng=np.random.default_rng(seed)
    for t in range(0,T,128):
        m=min(T-t,128)
        x=rng.normal(size=(m,packs,2,1024))
        fn(t+age,m,n,packs,x,s,opt,rule,std,a[t+1:t+m+1],bad)
    assert np.isfinite(a).all() and not np.any(bad)
    return a

def modes(path,opt,age=AGE):
    steps,n=path.shape[:2]
    theta,m,v=c.pack(path.reshape(-1,3,10),age)
    v=v.reshape(steps,n,8)*(1-.999**age)/(1-.999**np.arange(age,age+steps)[:,None,None])
    v=np.where((opt[None,:,5:6]>0),v[:1],v)
    a,b,l,cuts=c.coord(theta)
    J=c.jac(theta)[:,4:]
    D=c.FREQUENCY/(np.sqrt(v.reshape(-1,8))+1e-8)
    M=(J*D[:,None,:])@J.transpose(0,2,1)
    S=a+b
    eta=(response.rates(2,age,steps)[:,None]*opt[:,6]).ravel()
    d,R=np.linalg.eigh(M*(S*c.H0*eta)[:,None,None])
    R*=np.where(R[:,0:1]<0,-1,1)
    f=cuts-[1,-1]
    r=(R.transpose(0,2,1)@f[:,:,None])[...,0]
    def unflat(x):return x.reshape(steps,n,*x.shape[1:])
    return tuple(map(unflat,(d,R,f,r,S,l,D)))

def groups(mask):
    return np.where(np.diff(np.r_[False,mask,False].astype(int))!=0)[0].reshape(-1,2)
def test(seed,old=False):
    root=ROOT.parent/'overlap/slow/trial'
    st=np.load(root/f'pre-{seed}.npz')['states'][2]
    opt=np.array([policy(0,0),policy(0,0,rate=.75),policy(0,0,rate=1.3),policy(0,0,fixed=1)],float)
    path=trace(np.repeat(st[None],len(opt),0),opt,[seed,3 if old else 343],packs=4 if old else 1)
    if old:
        q=np.load(root/f'post-{seed}.npz')['state2']
        taps=[64,256,1024,2048,4096]
        print('exact saved states',np.max(abs(path[taps,0]-q[:,3])))
        np.testing.assert_array_equal(path[taps,0],q[:,3])
    d,R,f,r,S,l,D=modes(path,opt)
    a=np.linalg.norm(np.diff(f,axis=0),axis=2)/2
    for j in range(len(opt)):
        h=d[:,j,1]
        window=np.arange(len(h)-1)>1024
        hot=(a[:,j]>.0003)&window
        periods=groups(hot)
        periods=periods[periods[:,1]-periods[:,0]>=4]
        cross=np.flatnonzero(h>38)
        print(seed,j,'d>38',cross[:1],len(cross),'hot count',hot.sum(),'periods',periods[:5].tolist(),'max',np.max(a[window,j]),'dend',h[-1])
        if len(periods):
            k=periods[0,0];end=periods[0,1]
            print('cross',k,'d and A',h[k],a[k,j],'peak',h[k:end].max(),'prim frac',np.sum(np.diff(r[:,j,1])[hot]**2)/np.sum((2*a[hot,j])**2),'signed',np.mean((r[:-1,j,1]*r[1:,j,1])[hot]<0))
            if j==0:
                r0=np.arange(k-36,k+105,4)
                print('profile',np.c_[r0,h[r0],a[r0,j]*1000,r[r0,j,1]*1000].round(5))
    np.savez(ROOT/f'dev-{seed}.npz',path=path,opt=opt)
if __name__=='__main__':
    for i in sys.argv[1:]:test(int(i),True)
