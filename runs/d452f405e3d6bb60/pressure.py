"""Check the two post-crossing forces by a different integral and independent Cartesian samples."""
import numpy as np
from functools import cache
from scipy.special import expit,zeta
from acquire import agenda,HERE,WARM,SENTINEL,canonical,rng
from report import group,quant,stat


@cache
def rule(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (1+x)/2,w/2


def integral(w,n=48):
    A,C,L,J,D,B,K,E=w
    a=-A;rho=C*a/B;V=-B*E
    x,weights=rule(n)
    u=12*x[:,None]
    end=42+max(0,D)*a*max(L+rho,0)*u
    bound=np.clip((L+rho)*u*V,0,end)
    raw=np.zeros(2)
    for lo,hi in ((0,bound),(bound,end)):
        s=lo+(hi-lo)*x
        y=s/V-rho*u
        f=a*np.maximum(0,L*u-y)
        mass=12*weights[:,None]*(hi-lo)*weights*np.exp(-.5*(u*u+y*y))/(2*np.pi)
        z=u*expit(D*f-s)
        raw+=np.array([(mass*z).sum(),-E*(mass*z*z).sum()])/B
    return raw


def bounds(w):
    A,C,L,J,D,B,K,E=w
    a=-A;rho=C*a/B;V=-B*E
    I=np.array([np.log(2),np.pi**2/12,1.5*zeta(3.)])
    J=I-[.5,I[0],2*I[1]]
    U=np.array([np.sqrt(np.pi/2),2*np.sqrt(2/np.pi)])
    U2=np.array([2.,3.])
    S=np.array([I[1]/I[0],J[1]/J[0]])
    S2=np.array([I[2]/I[0],J[2]/J[0]])
    lower=1-np.array([1,2])*abs(D)*a*max(0,L+rho)*U-.5*(S2/V**2-2*rho*U*S/V+rho*rho*U2)
    top=np.array([I[0]/(2*np.pi*B),-E*J[0]/(2*np.sqrt(2*np.pi)*B)])
    return top,np.maximum(0,lower)


def cartesian(w,seed):
    A,C,L,J,D,B,K,E=w
    X,Y=rng(seed,6).standard_normal((2,65536))
    a=-A
    u=np.maximum(-X,0);x=np.maximum(X,0)
    j=np.maximum(a*(L*u-Y)+J*B*x,0)
    k=np.maximum(B*(Y+K*x)+C*a*u,0)
    z=D*j+E*k
    dl=np.where(Y<X,-expit(-z),expit(z))
    active=(X<0)&(k>0)
    # The two actual descent directions, derived through different uses of the weak input.
    dA=E*dl*C*X*active
    dC=-E*dl*(a*u)*(k>0)
    gain=-E*u*expit(z)*active
    err=max(abs(dA-C*gain).max(),abs(dC-a*gain).max())
    return np.array([gain.mean(),np.mean(gain**2)]),err,int(np.sum(active&(Y<X)))


def evaluate(panel,e):
    states=np.stack([canonical(s,j,p)[0] for s,j,p in zip(e['state'],panel['j'],panel['p'])])
    a,c,l,j,d,b,k,ee=states.T
    ok=(e['t']<=WARM-SENTINEL)&(a<0)&(b>0)&(ee<0)&(-a*c<=b)
    same=ok&(d<=0)
    print('First reversal pressure, all / valid / valid and D<=0',len(ok),ok.sum(),same.sum())
    print('outside cone or horizon',e['seed'][~ok],'D>0 inside',e['seed'][ok&(d>0)])
    top=[];lb=[];actual=[];sample=[];error=[];miss=[];check=[]
    for w,seed in zip(states[ok],e['seed'][ok]):
        g,h=bounds(w)
        true=integral(w)
        independent,err,opp=cartesian(w,seed)
        top.append(g);lb.append(h);actual.append(true);sample.append(independent);error.append(err);miss.append(opp)
        check.append(integral(w,80))
    top,lb,actual,sample,check=map(np.array,(top,lb,actual,sample,check))
    inside=same[ok]
    ratio=actual/top
    print('max derivative identity residual',max(error),'opposite active events',sum(miss),
          'quadrature 48 vs 80 rel peak',abs(actual/check-1).max())
    print('minimum lower and upper slack',np.min((ratio-lb)[inside],axis=0),np.min((1-ratio)[inside],axis=0))
    assert max(error)<1e-10 and sum(miss)==0
    assert np.min((ratio-lb)[inside])> -1.e-7 and np.max(ratio[inside])<1+1.e-7
    for m in range(2):
        print('power',m+1)
        quant('bound finite upper relative error vs integral',abs(top[inside,m]/actual[inside,m]-1))
        quant('lower factor',lb[inside,m])
        quant('per-state integral ratio all valid',ratio[:,m])
        print('median relative error <.02',np.median(abs(top[inside,m]/actual[inside,m]-1))<.02)
        pooled=sample[:,m].mean()/actual[:,m].mean()
        print('sample / integral',pooled,'within .03',abs(pooled-1)<.03)
        group('paired pressure over all valid starts',{'sample':sample[:,m],'integral':actual[:,m],
             'upper approximation':top[:,m],'sample minus integral':sample[:,m]-actual[:,m]})
        worst=np.argsort(abs(top[:,m]/actual[:,m]-1))[-5:]
        print('largest errors seed / top / integral / lower',np.column_stack([e['seed'][ok][worst],top[worst,m],
            actual[worst,m],lb[worst,m]]))


if __name__=='__main__':
    panel,e,f=agenda(HERE)
    evaluate(panel,e)
