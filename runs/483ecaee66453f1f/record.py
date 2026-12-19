"""Save the event clock and energy balance, counting absences and short returns."""
import numpy as np

from model import A,B,C,D,E,K,L,J,T0,WARM


EVENTS=('first','second','return','sustain64','joint','positiveD','open','Cup','Cup2',
        'negativeC','nA','nC','nCjoint','longest','length1','beforeC','xfirst',
        'dFirst','dSecond','badPremise','negSteps')
SAMPLES=np.array([0,1,4,8,16,32,64,128,256,512])


def eta(t):
    return .04/np.sqrt(2)*np.minimum(t/16384,1)*np.maximum(.01**(2*t/2**20),.01)


def first(ok):
    return int(ok.argmax()) if ok.any() else len(ok)


def entries(mask):
    # Negative at time 0 is included for interventions that begin with a kick.
    seq=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return seq[::2],seq[1::2]


def events(path):
    w=path[:,0]
    a,b,c,k,l,j,d,e=w.T
    starts,ends=entries(a<0)
    ups,downs=entries(c>0)
    up=ups[ups>0]
    lengths=ends-starts
    sustained=starts[lengths>=64]
    at=lambda v,i=0: v[i] if i<len(v) else len(a)
    t=at(starts)
    invalid=(a<0)&((b<=0)|(e>=0)|(-a*c>b))
    return np.array([t,at(starts,1),at(ends),at(sustained),first((a<0)&(c>0)),first(d>0),
                     first((a<0)&(d>0)),at(up),at(up,1),first(c<0),len(starts),len(up),
                     ((c[starts]>0)).sum(),lengths.max(initial=0),lengths[0] if len(lengths) else 0,
                     first((np.arange(len(a))>=t)&(c>0)),c[t] if t<len(a) else 0,
                     d[t] if t<len(a) else 0,d[starts[1]] if len(starts)>1 else 0,
                     invalid.sum(),(a<0).sum()])


def episodes(path,limit=12):
    starts,ends=entries(path[:,0,A]<0)
    t=starts[:limit]
    meta=np.zeros((limit,6))
    meta[:len(t)]=np.array([t,ends[:limit]-t,ends[:limit]>=len(path),
                           path[t,0,C],path[t,0,D],path[t,0,L]]).T
    return meta


def boundary(s,t):
    # Positive growing-mode projection after the kick when dose exceeds frontier.
    w,m,v=np.moveaxis(s,(-2,-1),(0,1))
    rate=eta(t)
    da,dc=np.sqrt(v[[A,C]]/(1-.999**(t+1)))+1e-8
    g=np.log(2)/(2*np.pi*w[B]*np.sqrt(da*dc))
    decay=1-.001*rate
    trace=decay+.9+.1*rate*g
    lam=.5*(trace+np.sqrt(trace**2-3.6*decay))
    inertia=.9*rate/(lam-.9)
    zero=w[A]-w[C]*np.sqrt(dc/da)
    full=zero-inertia*(m[A]/da-m[C]/np.sqrt(da*dc))
    return np.stack((full,zero,w[A]-w[C],w[A]-9*rate*m[A]/da,w[A],
                     zero-inertia*m[A]/da,w[A]+inertia*m[C]/np.sqrt(da*dc)),axis=-1)


def balance(path,t):
    # Exact U drift to the first entrance. Include changing clock and denominators.
    n=min(first(path[:,0,A]<0),len(path)-1)
    w,m,v=path[:n+1].transpose(1,0,2)
    a,c=w[:,A],w[:,C]
    age=t+np.arange(n+1)
    lr=eta(age)
    decay=1-.001*lr
    rho=.9*lr/(decay-.9)
    da,dc=np.sqrt(v[:,[A,C]].T/(1-.999**age))+1e-8
    p=a*m[:,A]-c*m[:,C]
    q=m[:,A]**2/da-m[:,C]**2/dc
    u=da*a*a-dc*c*c-2*rho*p
    g=(m[1:]-.9*m[:-1])/.1
    own=a[:-1]*g[:,A]-c[:-1]*g[:,C]
    y,h=lr[:-1],decay[:-1]
    terms=np.array([(h*h-1)*u[:-1],
                    h*h*(a[:-1]**2*np.diff(da)-c[:-1]**2*np.diff(dc)),
                    (2*h*h*rho[:-1]-1.8*h*(y+rho[1:]))*p[:-1],
                    -.2*h*(y+rho[1:])*own,
                    y*(y+2*rho[1:])*q[1:]])
    residual=np.max(abs(np.diff(u)-terms.sum(0)),initial=0.)
    lag=np.zeros(n)
    lag[8:]=-.2*h[8:]*(y[8:]+rho[9:])*(c[:-9]-c[8:-1])*g[8:,C]
    return np.r_[n,u[0],u[-1],terms.sum(1),residual,lag.sum()]
