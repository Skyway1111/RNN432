"""Independent autograd, analytic and replay checks. No tuning on new starts."""
import sys
from base import *
from paths import *
from jobs import inputs,forecast,observe,blind
from forks import design,predict,timing,release,pressure,swap,raw
from theory import qpair,edits,impulses,DOSE,SQ2

def torch_grad(s,xy,mode=0):
    import torch
    w=torch.tensor(s[0],requires_grad=True)
    a,b,c,k,l,j,d,e=w
    x,y=torch.from_numpy(xy)
    r=(a*x).relu()
    z=(b*x).relu()
    u=((a.detach() if mode==1 else a)*y+l*(r.detach() if mode==1 else r)+j*z).relu()
    v=(b*y+k*z+c*(r.detach() if mode==3 else r)).relu()
    def loss(f):
        return torch.nn.functional.binary_cross_entropy_with_logits(f,(y<x).double())
    g=torch.autograd.grad(loss(d*u+e*v),w,retain_graph=mode==9)[0]
    if mode==9:
        g[D]=torch.autograd.grad(loss(d*u+e*(b*y+k*z).relu()),w)[0][D]
    return g.numpy()

def move(s,g,t):
    w,m,v=s
    m=.9*m+.1*g
    v=.999*v+.001*g*g
    delta=eta(t)*m/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
    delta[D:]*=2
    return np.array([(1-.001*eta(t))*w-delta,m,v])

def torch_checks(seed,s,t,post):
    import torch
    from az.zoo import initialize,snapshot,training,update,flat
    torch.set_num_threads(1)
    learner=training(initialize(seed,(2,2)).double())
    xy=rng(seed,0).standard_normal((128,2,1024))
    path=native(from_flat(flat(learner[0])),0,128,rng(seed,0),True)
    err=0.
    for i,batch in enumerate(xy):
        x=torch.from_numpy(batch.T)
        update(learner,x,(x[:,1]<x[:,0]).long())
        err=max(err,abs(path[i+1]-from_flat(snapshot(learner))).max())
    check=rule=shock=0.
    for start in [s,post]:
        gen=lambda:rng(seed,901)
        x=gen().standard_normal((100,2,1024))
        for modes,ds in [(list(range(9)),8),([0,9,10,11,12,13],96)]:
            p,d=branch(np.repeat(start[None],len(modes),axis=0),t,gen(),100,modes,ds)
            np.testing.assert_array_equal(p[0],native(start,t,t+100,gen(),True))
            for i in (0,1,4,7,8,9,63,95,96,99):
                for arm,mode in enumerate(modes):
                    z=p[arm,i]
                    f=torch_grad(z,x[i])
                    if mode==1 and i<ds or mode==2 and 0<i<=ds:
                        g=torch_grad(z,x[i],1)
                    elif mode in (3,9) and i<ds:
                        g=torch_grad(z,x[i],mode)
                    else:
                        g=f.copy()
                        if mode==4 and 0<i<=ds:
                            g[A]+=d[1,i-1]
                        if mode in (5,6,7,8,10,11,12,13) and i<ds:
                            k={5:A,6:L,7:K,8:C,10:D,11:E,12:L,13:C}[mode]
                            g[k]+=d[1,i]*(-1 if mode in (5,10) else SQ2 if mode>=12 else 1.)
                    rule=max(rule,abs(np.linalg.norm(g-f)-abs(d[arm,i])))
                    check=max(check,np.max(abs(move(z,g,t+i)-p[arm,i+1])))
        a,b,c,k,l,j,d,e=start[0]
        z=rng(seed,923).standard_normal((1,26))
        v=sim(start,t,1,z,4)
        g=moments(start[0],False,z[:,:24].copy())[1][0].copy()
        if a<0 and d<0 and l<1 and b>0 and -b*e>20 and j<0 and a*d<.10 and abs(a*c)<.05*b:
            q,u=qpair(l)
            from scipy.integrate import quad
            lo=np.arctan(max(-l,0))
            cov=np.array([[quad(lambda x:f(x)*h(x)/(4*np.pi),lo,np.pi/2)[0]
                           for f in (np.cos,np.sin)] for h in (np.cos,np.sin)])
            m=np.array([u,q-l*u])
            raw=m+np.linalg.cholesky(cov-np.outer(m,m))@z[0,24:]/32
            q=l*raw[0]+raw[1]
            g[L]=-a*d*raw[0]
            g[D]=-a*q
            g[A]=g[-1]-d*q
        shock=max(shock,np.max(abs(v[1]-move(start,g[:8],t))))
    # No new gradients, replay every moment displacement in the original ten-dimensional norm.
    y=edits(s,t)
    for i in range(64):
        y=np.stack([move(x,np.zeros(8),t+i) for x in y])
    diff=(y[1:,0]-y[0,0]);diff[:,D:]/=SQ2
    match=np.max(abs(np.linalg.norm(diff,axis=1)-DOSE*np.prod(1-.001*eta(t+np.arange(64)))))
    print('torch',torch.__version__,'seed',seed,'prefix128, edits, dose, shock, moment-equivalence errors',
          err,check,rule,shock,match)
    assert max(err,check,rule,shock,match)<1e-10

def geometry_checks(w):
    from fractions import Fraction
    checked=0
    for row in w:
        a,b,c,k,l,j,d,e=map(lambda x:Fraction(float(x)),row)
        signs=set()
        for x in (-1,1):
            r=max(0,x*a);v=max(0,x*b)
            m=l*r+j*v
            n=c*r+k*v
            # A continuous one-dimensional piecewise-linear score attains a strict
            # sign either at a knot or in a tail. Exact rational arithmetic here.
            roots=[-m/a,-n/b]
            for y in roots:
                score=d*max(a*y+m,0)+e*max(b*y+n,0)
                if score:signs.add(score>0)
            for y in (-1,1):
                slope=d*max(y*a,0)+e*max(y*b,0)
                if slope:signs.add(slope>0)
        assert (len(signs)==2)==support(row)==(geometry.support(geometry.regions(row,1))==3)
        checked+=1
    print('independent rational signs',checked)
    theta=2*np.pi*(np.arange(131072)+.341)/131072
    x,y=np.cos(theta),np.sin(theta)
    err=0.
    for i,row in enumerate(w[:32]):
        a,b,c,k,l,j,d,e=row
        p=1-2*(i%2)
        r=np.maximum(0,a*x);v=np.maximum(0,b*x)
        z=p*(d*np.maximum(0,a*y+l*r+j*v)+e*np.maximum(0,b*y+c*r+k*v))
        code=np.sign(z).astype(int)+1+3*(p*(y-x)<0)
        m=np.bincount(code,minlength=6).reshape(2,3)/len(y)
        err=max(err,np.max(abs(m-geometry.mass(geometry.regions(row,p)))))
    print('max angular cell mass error vs uniform rays',err)
    assert err<5e-5

def check(dev=False):
    from forks import datasets
    base,z=datasets(dev)
    which=np.where(z['land'][:,:,7]<=H)
    assert len(which[0])
    i,j=which[0][0],which[1][0]
    first=np.where(base['take'])[0][i]
    seed=int(base['seed'][first])
    t=int(base['t'][first])
    torch_checks(seed,base['z'][first],t,z['cut'][i,j,7])
    geometry_checks(z['w'].reshape(-1,8))

if __name__=='__main__':
    check('dev' in sys.argv)
