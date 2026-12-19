import numpy as np
from pathlib import Path
from time import process_time
from track import AGE,ROOT,policy,modes,groups
from az.native import kernel,INT,F64,I32
from az import centers as c,overlap as o
from forecast import evolve
import sys
T=6144
names=['quiet','lo','hi','fixed','beta80','beta95','first','second','same','usual']
def design():
    def q(rate=1,beta=.9,dir=0,fixed=0):
        return [*policy(0,0,rate=rate,fixed=fixed),beta,dir]
    return np.asarray([q(),q(.75),q(1.3),q(fixed=1),q(beta=.8),q(beta=.95),q(dir=1),q(dir=2),q(dir=3),[*policy(),.9,0]],float)
def limit(beta):return 2*(1+beta)/(1-beta)
def follow(start,opt,seed,T=T,age=AGE,strict=True):
    v,w=c.nodes(32);rule=np.r_[.5*v*v,4*np.pi*w*v]
    fn=kernel(__file__,'turn',(INT,INT,INT,F64,F64,F64,F64,F64,F64,I32),*o.FLAGS)
    n=len(opt)
    a=np.empty((T+1,n,3,10));a[0]=start
    s=a[0].copy()
    opt=np.ascontiguousarray(opt,float)
    bad=np.zeros(n,np.int32)
    std=np.sqrt(s[:,2]/(1-.999**age))
    rng=np.random.default_rng(seed)
    for t in range(0,T,128):
        m=min(T-t,128)
        x=rng.normal(size=(m,2,1024))
        fn(t+age,m,n,x,s,opt,rule,std,a[t+1:t+m+1],bad)
    assert np.isfinite(a).all()
    if strict:assert not np.any(bad)
    return a,bad

def record(path,opt):
    B=opt[:,7]
    lim=limit(B)
    d,R,f,proj,S,width,D=modes(path,opt)
    nd=d.copy()
    nd[:,opt[:,8]==1,1]*=.6
    nd[:,opt[:,8]==2,0]*=.6
    first=nd.argmax(-1)
    u=np.take_along_axis(R,first[:,:,None,None],axis=3)[:,:,:,0]
    v=(np.diff(f,axis=0)/2)
    a=np.linalg.norm(v,axis=2)
    power=(v*u[:-1]).sum(2)
    measure=[]
    for j in range(len(opt)):
        x=nd[:,j].max(1)
        crossing=np.flatnonzero(x>=lim[j])
        hot=(a[:,j]>.0003)&(np.arange(len(a))>=1024)
        pp=groups(hot)
        pp=pp[pp[:,1]-pp[:,0]>=4]
        i=pp[0,0] if len(pp) else T+1
        k=crossing[0] if len(crossing) else T+1
        ix=slice(min(T,i),min(i+32,T))
        frac=(power[ix,j]**2).sum()/max(1e-50,(a[ix,j]**2).sum())
        al=np.sum((v[1:,j]*v[:-1,j]).sum(1)[ix]<0)/max(1,len(v[1:,j][ix]))
        tail=(f[-1024:,j]**2).sum(1)
        measure.append([k,i,frac,al,x[min(i,T)],x[min(k,T)],x[-1024:].mean(),np.mean(tail),np.mean(a[-1024:,j]**2),S[-1,j],hot.sum()])
    return np.array(measure)
if __name__=='__main__':
    t0=process_time()
    opt=design()
    rows=[];init=[]
    for j,file in enumerate(sorted(ROOT.glob('dev-*.npz'))[:int(sys.argv[1])]):
        fi=np.load(file)
        init.append(fi['path'][0,0])
        z,bad=follow(init[-1],opt,[int(file.stem.split('-')[-1]),344])
        rows.append(record(z,opt))
    x=np.array(rows)
    s=np.repeat(np.stack(init),len(opt),0)
    cfg=np.tile(opt,(len(init),1))
    out=evolve(s,cfg,beta=cfg[:,7],block=16)
    p=out[0].reshape(-1,len(opt))
    E=out[5].trace(axis1=1,axis2=2).reshape(-1,len(opt))
    print('n,sec',len(rows),process_time()-t0)
    print('mean t1 t2 projected altern d1 d0 dbar E Edif S hotn predcross predE')
    for k,m in enumerate(names):
        line=np.r_[x[:,k].mean(0),p[:,k].mean(),E[:,k].mean()]
        print(m,*['%.5g'%v for v in line])
    print('ranges',x[:,:,:2].min(0).T,x[:,:,:2].max(0).T)
