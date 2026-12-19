"""Propagation before the first instability. No sampled inputs or learned regression."""
import numpy as np
from az import centers as c,response
from track import AGE

def mode(theta,den,rate):
    a,b,lam,ct=c.coord(theta)
    D=c.FREQUENCY/(np.sqrt(den)+1e-8)
    J=c.jac(theta)[:,4:]
    M=(J*D[:,None,:])@J.transpose(0,2,1)
    eig,W=np.linalg.eigh(M)
    q=(a+b)*c.H0*rate
    return (q*eig[:,1]),W[:,:,1]

def field(th,den,project=True):
    a,b,lam,ct=c.coord(th)
    g=c.rebuild(th,c=np.broadcast_to([1,-1],ct.shape))
    F,Q=c.flux(g)
    D=c.FREQUENCY/(np.sqrt(den)+1e-8)
    G=c.jac(g)
    J=G[:,4:]
    M=(J*D[:,None,:])@J.transpose(0,2,1)
    L=np.linalg.solve(M,J*D[:,None,:]).transpose(0,2,1)
    step=D*(F[:,None,:]@G)[:,0]-.001*th
    lam=(J@step[:,:,None])
    offset=np.linalg.solve(M,lam)[:,:,0]/((a+b)*c.H0)[:,None]
    if project:
        step-=(L@lam)[:,:,0]
    G[:,4:]=0
    noise=((Q-F[:,:,None]*F[:,None,:])@G*G).sum(1)/1024
    vnext=noise+((step+.001*th)/D)**2
    return step,vnext,offset,J,L

def predict(start,opt,*,T=5120,age=AGE,block=32,beta=.9,rule='full'):
    # opt n,7. Frozen denominators included as a negative control.
    n=len(opt)
    theta,m,v=c.pack(start,age)
    fixed=v.copy()
    lr=response.rates(2,age,T+1)
    e0=lr[0]*opt[:,6]
    d0,U0=mode(theta,v,e0)
    step,V,center,J,L=field(theta,v)
    u=m*c.FREQUENCY/(np.sqrt(v)+1e-8)
    tang=u-(L@(J@u[:,:,None]))[...,0]
    jump=(L@(center+[1.,-1.]-c.coord(theta)[-1])[:,:,None])[...,0]
    if rule not in ['static','noshift']:
        theta+=jump-(beta/(1-beta)*e0[:,None])*tang
    q=np.zeros(n)
    times=np.full(n,T+1,dtype=float)
    vec=U0.copy()
    threshold=2*(1+beta)/(1-beta)
    initially=d0>=threshold
    times[initially]=0
    ds=[d0]
    t=0
    while t<T:
        k=min(block,T-t)
        eta=opt[:,6]*lr[t:t+k].mean()
        D=np.where(opt[:,5:6]==1,fixed,v)
        vfac=lambda dx:.999**dx*(1-.999**(age+t))/(1-.999**(age+t+dx))
        if rule!='static':
            step,V,*_=field(theta,D,rule!='direct')
            if rule!='euler':
                f=vfac(.5*k)
                hd=np.where(opt[:,5:6]==1,fixed,f*v+(1-f)*V)
                ht=theta+.5*k*eta[:,None]*step
                step,V,*_=field(ht,hd,rule!='direct')
            delta=step*k*eta[:,None]
            if rule!='fixedshape':theta+=delta
        else:
            V=np.zeros_like(v)
        f=vfac(k)
        v=f*v+(1-f)*V
        t+=k
        d,vec1=mode(theta,np.where(opt[:,5:6]==1,fixed,v),opt[:,6]*lr[t])
        crossed=(d>=threshold)&(times>T)
        times[crossed]=t-k+k*(threshold-ds[-1][crossed])/(d[crossed]-ds[-1][crossed])
        vec[crossed]=vec1[crossed]
        ds.append(d)
        if (times<=T).all():break
    return times,vec,np.stack(ds)

if __name__=='__main__':
 from track import ROOT,modes,groups
 import sys
 z=[];Y=[];U=[];opts=[]
 for file in sorted(ROOT.glob('dev-*.npz')):
    a=np.load(file)
    path=a['path']
    opt=a['opt']
    d,R,f,r,S,l,D=modes(path,opt)
    amp=np.linalg.norm(np.diff(f,axis=0),axis=2)/2
    for j in range(len(opt)):
        hot=(amp[:,j]>.0003)&(np.arange(len(amp))>1024)
        g=groups(hot)
        k=g[g[:,1]-g[:,0]>=4]
        ix=np.flatnonzero(d[:,j,1]>38)
        Y.append([ix[0] if len(ix) else 6145,k[0,0] if len(k) else 6145])
        z.append(path[0,j]);opts.append(opt[j]);U.append(R[ix[0] if len(ix) else -1,j,:,1])
 z=np.stack(z);Y=np.array(Y);U=np.stack(U);opts=np.stack(opts)
 np.set_printoptions(precision=4,suppress=True)
 print('n',len(z),'observed d vs first hot',np.quantile(Y.reshape(-1,4,2),[0,.5,1],axis=0))
 for rule in sys.argv[1:] or ['full','noshift','static','fixedshape','euler']:
    k=rule.split('-')
    tm,v,ds=predict(z,opts,T=6144,block=int(k[-1]) if len(k)>1 else 32,rule=k[0])
    err=(tm[:,None]-Y).reshape(-1,4,2)
    print(rule,'time first group',tm[:4],'mean error',err.mean(0).T,'sd',err.std(0).T,'minimum projected cosine',np.min(abs(np.sum(v*U,1))))
    print('mae',abs(err).mean(0).T,'r', [np.corrcoef(tm[j::4],Y[j::4,0])[0,1] for j in range(3)])
