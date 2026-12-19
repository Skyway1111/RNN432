"""Reference autograd, adaptive integration and exact angular checks on fitted and unfit starts."""
import argparse

import numpy as np
from scipy.integrate import quad
from scipy.special import expit
import torch

import acquire
from common import AGE, ARMS, CACHE, CHECK, HERE, NAMES, SIG, canon, geometry, rate
from az import tiny, zoo


def oracle(w):
    a, r, d = w[:2], w[2:6].reshape(2,2), w[8:]-w[6:8]
    correct, tie = 0.,0.
    for s in (-1,1):
        c = r@np.maximum(0.,s*a)
        slopes = [-np.inf,*(-c/a),s,np.inf]
        for mask in ([True,False],[False,True],[True,True]):
            e = d*mask
            if e@a:
                slopes.append(-(e@c)/(e@a))
        t = np.unique(np.arctan(slopes))
        for left, right in zip(t,t[1:]):
            y = np.tan((left+right)/2)
            score = d@np.maximum(a*y+c,0.)
            correct += (right-left)*((score>0)==(s>y))
            tie += (right-left)*(score==0)
    return np.array([1-correct/(2*np.pi),tie/(2*np.pi)])


def control(x,w,response=False,linear=False):
    """Independent autograd of c, with its raw logistic term integrated using adaptive quadrature."""
    a,R,d=w[:2],w[2:6].reshape(2,2),w[8:]-w[6:8]
    S=-(d@a)
    signs=torch.tensor(SIG)
    c=(torch.relu(signs[:,None]*a)@R.T@d)/S
    u=x[:,0].abs()
    z=S*(c[(x[:,0]<0).long()]*u-x[:,1])
    residual=torch.sigmoid(z)-(x[:,0]>x[:,1]).double()
    out=0.
    for i in range(2):
        t=float(c[i].detach())
        v=float(S.detach())
        # E sigmoid(S(cu-y)) conditional on sign from a logistic convolution.
        h=np.hypot(1.,t)
        integrand=lambda z: 2*expit(z)*expit(-z)*np.exp(-.5*(z/(v*h))**2)
        ubar=(t/h*quad(integrand,0,np.inf,epsabs=1e-14,epsrel=1e-13)[0]-SIG[i]/np.sqrt(2))/np.sqrt(8*np.pi)
        mask=((x[:,0]<0)==bool(i))
        delta=(residual*u*mask).mean()-ubar
        baseline=v*(x[:,0]-x[:,1])
        def centermean(boundary):
            scale=np.hypot(1.,boundary)
            q=quad(lambda z: 2*expit(z)*expit(-z)*np.exp(-.5*(z/(v*scale))**2),0,np.inf)[0]
            return (boundary/scale*q-SIG[i]/np.sqrt(2))/np.sqrt(8*np.pi)
        if response:
            anchored=torch.sigmoid(baseline)-(x[:,0]>x[:,1]).double()
            delta-=((anchored*u*mask).mean()-centermean(SIG[i]))
        if linear:
            dx=1e-5
            slope=(centermean(SIG[i]+dx)-centermean(SIG[i]-dx))/(2*dx)
            weight=torch.sigmoid(baseline)*torch.sigmoid(-baseline)
            delta=(v*(weight*u*u*mask).mean()-slope)*(t-SIG[i])
        out=out+c[i]*float((S*delta).detach())
    return torch.autograd.grad(out,w)[0].numpy()


def manual(w,X,Y,k,doses=None):
    x=torch.tensor(X.T.copy())
    y=torch.tensor(Y.T.copy())
    par=torch.tensor(w,requires_grad=True)
    def g(u):
        a,R,O=par[:2],par[2:6].reshape(2,2),par[6:].reshape(2,2)
        h=torch.relu(a*u[:,0:1])
        h=torch.relu(h@R.T+a*u[:,1:2])
        loss=torch.nn.functional.cross_entropy(h@O.T,torch.argmin(u,1))
        return torch.autograd.grad(loss,par)[0].numpy()
    base=g(x)
    left,right=base.copy(),base.copy()
    if k==1: left-=control(x,par)
    if k==2: right-=control(x,par)
    if 3<=k<=7:
        p=x[:512].clone()
        p[:,0]=p[:,0].abs()
        n=-p
        if k in (4,6):
            n=torch.where(n[:,1:]<0,n.flip(1),n)
        if k==7:
            n=x[512:].clone()
            n[:,0]=-n[:,0].abs()
        left=g(torch.cat([p,n]))
        if k in (5,6): right=left.copy()
    if k==8: left=g(torch.cat([x,x.flip(1)]))
    if 11<=k<16:
        paired=torch.cat([x,x.flip(1)])
        left=g(paired)+[-1,1,-2,-.5,-1][k-11]*control(paired,par,True,k==15)
    if k>=16:
        left-=control(x,par)
        a,R,d=par[:2],par[2:6].reshape(2,2),par[8:]-par[6:8]
        S=-(d@a)
        c=(torch.relu(torch.tensor(SIG)[:,None]*a)@R.T@d)/S
        energy=S.detach()*(c@torch.tensor(doses[k-16]))
        left+=torch.autograd.grad(energy,par)[0].numpy()
    if k==9: left=g(torch.cat([x,y]))
    if k==10: left=g(torch.cat([x[:512],x[:512].flip(1)]))
    return np.stack([left,right])


def stock(s,start,steps):
    net=zoo.initialize(int(s),(2,2)).double()
    agent=zoo.training(net)
    if start is not None:
        offset=0
        for par in net.parameters():
            idx=slice(offset,offset+par.numel())
            par.data.copy_(torch.tensor(start[0,idx]).reshape(par.shape))
            agent[1].state[par]={'step':torch.tensor(float(AGE)),
                                 'exp_avg':torch.tensor(start[1,idx]).reshape(par.shape),
                                 'exp_avg_sq':torch.tensor(start[2,idx]).reshape(par.shape)}
            offset+=par.numel()
    t0=0 if start is None else AGE
    X=acquire.batch(s, int(t0>0),steps)
    for j,b in enumerate(X):
        agent[1].param_groups[0]['lr']=float(rate(t0+j))
        x=torch.tensor(b.T.copy())
        zoo.update(agent,x,torch.argmin(x,1))
    out=np.zeros((1,3,10))
    if start is None: out[0,0]=tiny.initial(int(s))
    else: out[0]=start
    acquire.step(out,np.array([ARMS['N']]),t0,acquire.history(1,t0),X,X)
    return abs(zoo.snapshot(agent)-out[0]).max()


def audit(s,start,n,schedule):
    cfg=np.array(list(ARMS.values()))
    c=np.repeat(start[None],len(cfg),axis=0)
    ref=c.copy()
    h=acquire.history(len(c),AGE)
    X,Y=(acquire.batch(s,j,n) for j in (1,2))
    stats=np.zeros(5)
    for j,(x,y) in enumerate(zip(X,Y)):
        sums,gs=acquire.step(c,cfg,AGE+j,h,x[None],y[None],schedule=schedule)
        for a,(k,b1,b2) in enumerate(cfg):
            g=manual(ref[a,0],x,y,int(k),schedule[0])
            stats[0]=max(stats[0],abs(g-gs[a]).max())
            w,m,v=ref[a]
            m*=b1
            m+=(1-b1)*g[0]
            v*=b2
            v+=(1-b2)*g[1]**2
            eta=rate(AGE+j)
            w*=1-.001*eta
            w-=eta*m/(1-.9**AGE*b1**(j+1))/(np.sqrt(v/(1-.999**AGE*b2**(j+1)))+1e-8)
            stats[1:4]=np.maximum(stats[1:4],abs(ref[a]-c[a]).max(-1))
            stats[4]=max(stats[4],abs(oracle(c[a,0])-sums[a,:2]).max())
    return stats


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    p.add_argument('--n',type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(1)
    folder=HERE if args.held else CACHE
    cp=np.load(folder/'cut.npz')
    prefix=[]
    for s,w,cut in zip(cp['seeds'][:args.n],cp['initial'],cp['state']):
        stockerr=stock(s,None,64)
        native=tiny.train(w,[s,0],AGE)[-1,0]
        prefix.append([stockerr,abs(native-cut[0]).max()])
    print('prefix',len(prefix),'stock 64 and independent az.tiny 8192 max',np.max(prefix,0))
    if np.max(prefix)>=1e-7:
        print('FAIL free-run az.tiny match at 1e-7. See check_prefix for gate crossings, local tests and impact.')
    assert np.max(np.array(prefix)[:,0])<1e-10
    rows,posts=[],[]
    schedules=np.load(folder/'forecast.npz')['bias']
    for row,i in enumerate(np.flatnonzero(cp['ok'])[:args.n]):
        s,start=cp['seeds'][i],cp['state'][i]
        rows.append(audit(s,start,8,schedules[row]))
        posts.append(stock(s,start,64))
    print('forks',len(rows),'x',len(ARMS),'x8 steps. max errors gradient,W,m,v,angle',np.max(rows,0))
    print('stock N 64 post max',max(posts))
    assert np.max(rows)<1e-10 and max(posts)<1e-9
    future=np.load(folder/'future.npz')
    err=[]
    for w in future['state'][:,:,:,0].reshape(-1,10):
        _,c,l,h,_=geometry(canon(w))
        expected=[np.sum(abs(np.arctan(np.where(h<l,h,c))-SIG*np.pi/4))/(2*np.pi),
                  np.maximum(0,np.arctan(l)-np.arctan(h)).sum()/(2*np.pi)]
        err.append(abs(oracle(w)-expected).max())
    print('exact sectors vs analytic all post checkpoints',len(err),'max',max(err))
    assert max(err)<1e-12


if __name__=='__main__':
    main()
