"""A Cartesian integral independent of the angular moment code and raw batch gradient."""
from functools import cache
import sys

from scipy.optimize import brentq,minimize_scalar
from scipy.special import expit,roots_legendre

from base import *
from theory import R, SQ2, Z, qpair

V=256.
ALPHAS=(-.001,-.025,-.1,-.2,-.4,-.6,-.8,-1.,-1.2,-2.)

@cache
def nodes(n):
    x,w=roots_legendre(n)
    return 6*(x+1),6*w

def F(l,alpha,v=V,n=80):
    """gL/(aD), C=0, -1≤L, α=aD. The label term is constant here."""
    y,m=nodes(n)
    u=y[:,None]
    um=u*m[:,None]*np.exp(-.5*u*u)
    b=min(l,0)*u-y
    positive=np.sum(um*m*np.exp(-.5*b*b)*expit(alpha*(l*u-b)))
    if l>0 and np.isfinite(v):
        h=np.minimum(l*u,48/v)/12
        b=h*y
        positive+=np.sum(um*m*h*np.exp(-.5*b*b)*expit(alpha*(l*u-b)-v*b))
    return positive/(2*np.pi)-(1-1/SQ2)/(2*np.sqrt(2*np.pi))

def cross(alpha,v=V,n=80):
    fn=lambda l:F(l,alpha,v,n)
    a=brentq(fn,-1.,0.) if fn(0)>0 else np.nan
    if fn(0)<=0 or alpha>=0:
        return a,np.nan
    b=brentq(fn,0.,5/abs(alpha))
    return a,b

def fold(v):
    def peak(a):
        opt=minimize_scalar(lambda l:-F(l,a,v,n=120),bounds=(0,8/v),method='bounded',options={'xatol':1e-13})
        return opt.x,-opt.fun
    crit=brentq(lambda a:F(0.,a),-2,0.)
    alpha=brentq(lambda a:peak(a)[1],-2,crit)
    mid=(alpha+crit)/2
    x,_=peak(mid)
    lo=brentq(lambda u:F(u,mid,v),0,x)
    hi=brentq(lambda u:F(u,mid,v),x,5.)
    return alpha,peak(alpha)[0],mid,lo,x,hi

def describe():
    crit=brentq(lambda a:F(0.,a),-3.,0.)
    print('finite root theory, critical α at L=0, limiting root',crit,STAR)
    print('α, F(0), negative, positive infinity, positive V=256, extrapolated linear negative')
    for a in ALPHAS:
        x,y=cross(a)
        x0,y0=cross(a,np.inf)
        slope=-Z*(1+STAR**2)**1.5*(1+STAR*(np.pi/2+np.arctan(STAR)))/(8*np.pi)
        print(a,F(0.,a),x,y0,y,STAR+slope*a)
    print('V, fold α, fold L, midpoint α, left root, maximum, right root')
    for v in (4,8,16,32,64,256,1024,4096):
        print(v,*fold(v))
    print('at α positive')
    for a in (.02,.4,1.,2.):
        print(a,cross(a)[0])

def grid():
    rows=[]
    for a in ALPHAS:
        x,y=cross(a)
        if np.isfinite(x):
            for h in (-.025,.025):
                rows.append((0,a,x,x+h))
            for h in (-.15,.15):
                rows.append((1,a,y,y*(1+h)))
        else:
            for l in (-.9,-.45,-.1,0.,.1,.5,2.):
                rows.append((2,a,0.,l))
    for a in (.02,.4,1.,2.):
        x=cross(a)[0]
        for h in (-.025,.025):
            rows.append((3,a,x,x+h))
    for i,v in enumerate((4.,32.)):
        _,_,alpha,lo,peak,hi=fold(v)
        for l in (0.,peak,2*hi):
            rows.append((4+i,alpha,lo if l<peak else hi,l))
    return np.array(rows)

def numeric():
    points=grid()
    a=points[:,1];l=points[:,3]
    w=np.zeros((len(a),8))
    w[:,A]=-np.abs(a)
    w[:,B]=8.
    w[:,D]=np.sign(a)
    vv=np.where(points[:,0]==4,4.,np.where(points[:,0]==5,32.,V))
    w[:,E]=-vv/8
    w[:,L]=l
    w[:,J]=-.5
    w[:,K]=-1.
    cart=np.array([F(x,u,v) for x,u,v in zip(l,a,vv)])
    refined=np.array([F(x,u,v,n=144) for x,u,v in zip(l,a,vv)])
    angular=moments(w,True)[0][:,L]/a
    return dict(points=points,w=w,cart=cart,refined=refined,angular=angular)

def draw(gen,w,count):
    batches=[]
    for h in range(0,count,256):
        xy=gen.standard_normal((min(count-h,256),2,1024))
        batches.append(gradient(w,xy)[:,:,L])
    return np.concatenate(batches,axis=1)

def measure(z,seed,count):
    v=draw(rng(seed,0),z['w'],count)/z['points'][:,1,None]
    avg=v.mean(1)
    se=v.std(1,ddof=1)/np.sqrt(count)
    return dict(**z,avg=avg,se=se,pct=(v>0).mean(1),chunks=v.reshape(len(v),-1,64).mean(2))

def report(z):
    describe()
    print('group (0 negative,1 positive,2 vanished,3 positive α, 4/5 two positive roots V4/32), α, predicted root, L, Cartesian, polar, MC, SE, batch positive fraction, z')
    levels,a,root,l=z['points'].T
    print(np.column_stack([z['points'],z['cart'],z['angular'],z['avg'],z['se'],z['pct'],
                           (z['avg']-z['cart'])/z['se']]).round(8))
    print('max abs error refined, polar',abs(z['cart']-z['refined']).max(),abs(z['cart']-z['angular']).max())
    for i in range(6):
        mask=levels==i
        actual=z['avg'][mask]>0
        scores=lambda forecast: np.mean(actual==forecast)
        print('group n, correct finite, L*, zero, linear, batch min |z|',i,len(actual),scores(z['cart'][mask]>0),
              scores(l[mask]>STAR),scores(l[mask]>0),scores(qpair(l[mask])[1]+a[mask]*(1+l[mask]*(np.pi/2+np.arctan(l[mask])))/(8*np.pi)>0),
              np.min(abs(z['avg'][mask]/z['se'][mask])))

if __name__=='__main__':
    if sys.argv[1]=='dev':
        z=measure(numeric(),2218400,128)
        report(z)
    elif sys.argv[1]=='predict':
        save(ROOT/'finitepred.npz',numeric())
    elif sys.argv[1]=='run':
        z=load(ROOT/'finitepred.npz')
        save(ROOT/'finite.npz',measure(z,2217998,4096))
        small={k:v[-6:] for k,v in z.items()}
        save(ROOT/'fold.npz',measure(small,2217997,32768))
    else:
        report(load(ROOT/'finite.npz'))
        z=load(ROOT/'fold.npz')
        print('Independent high-precision fold vs finite expectation, ±1.96 SE')
        print(np.column_stack([z['points'],z['cart'],z['avg'],1.96*z['se']]))
