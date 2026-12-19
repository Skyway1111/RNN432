"""Two active units with opposite input polarities. Theta columns are the signs +1,-1."""
import numpy as np
from scipy.special import expit,zeta
from scipy.stats import norm
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
from two_gate import solve,status,weights
def directions(w):
    p=w[:2].argmax()
    col=np.array([p,1-p])
    t=1/np.outer(abs(w[8:]-w[6:8]),abs(w[:2]))
    return t,col

def reset(w,rho=0.):
    t,sender=directions(w)
    z=solve(w[None])
    new=w.copy()
    new[2:6]+=((rho-1)*t*z['lambda0'][0,np.argsort(sender)]).ravel()
    return new

def formula(a,b,l,h):
    if h<=l:return np.nan,np.inf
    w=h-l
    x=3*zeta(3)/(8*np.pi*w*w)*(a**(-3)+b**(-3))
    tol=15*zeta(5)/(2*zeta(3))*max(1/a**2,1/b**2,(1+h*h)/(a*w)**2,(1+l*l)/(b*w)**2)
    return x,tol

def moment(a,b,l,h,k=1,rad=np.inf,size=50):
    # In units v=margin and r=|x| * (h-l)*slope/v each outside interval is a strip.
    if h<=l:return np.nan
    w=h-l
    x,wt=leggauss(size)
    r=(1+x)*.5
    def edge(s,d):
        c=np.hypot(r/w,1+d*r/w)/s
        high=np.minimum(60,rad/c)
        v=r[:,None]*high
        J=np.sum((v**(k+1)*expit(-v)**k*np.exp(-.5*(v*c)**2))*wt[:,None],axis=0)*high/2
        return np.dot(r**k*wt*.5,J)/(2*np.pi*s**(k+2)*w**(k+1))
    return edge(a,l)+edge(b,-h)

def parameters(w):
    q=solve(w[None]); A,B=q['margin'][0]
    for j in range(2):
        l=q['lo'][0,j];h=q['hi'][0,j]
        if l<=(1-2*j)<=h:yield (1-2*j,A,B,l,h)

def pressure(s,a,b,l,h,x,y):
    u=s*x
    pos=y>h*u
    neg=y<l*u
    return np.where(u>0,u*expit(-np.maximum(a*(y-l*u),b*(h*u-y)))*(pos|neg),0)
def demo():
    rng=np.random.default_rng(885830)
    for g in [1,2]:
        for i in [21,22,23,24,25,26,28,30]:
            w=weights(g,2**i)
            z=solve(w[None])
            np.testing.assert_allclose(solve(reset(w)[None])['cut'],z['cut'])
            for s,a,b,l,h in parameters(w):
                pred,tol=formula(a,b,l,h)
                measure=moment(a,b,l,h);m=moment(a,b,l,h,2)
                assert 1.-tol<measure/pred<=1.000000001
                top=[moment(a,b,l,h,rad=np.sqrt(-2*np.log(1-r)))/measure for r in [.0001,.001,.01,.05]]
                print(g,i,s,'slopes',np.round([a,b],2),'log10 pressure',round(np.log10(measure),3),'err/tol',round(1.-measure/pred,6),round(tol,6),'eff samples',round(1024*measure**2/m,4),'shares',np.round(top,3))
                if g==1 and s==1:
                    x,y=rng.normal(size=(2,1024*512))
                    q=pressure(s,a,b,l,h,x,y)
                    print('iid deviations',round((q.mean()-measure)/np.sqrt((m-measure**2)/len(x)),3))
if __name__=='__main__':demo()
