"""Fixed forecasts. No access to the evaluation decisions."""
import hashlib
from adjoint import *
from rank import ranks
from shapes import axes, polynomial, spline, KNOTS

# Costs in project MAC equivalents: one CDF or sqrt costs ten.
# (forward + backward + setup) per context, then incremental cost per draw.
FWD=2880
ADJ=FWD+16+160+160+9*256+160  # 5680
PRICE=(ADJ,192)
N=3072
REPS=32
J=32


def cases():
    for b in range(6):
        yield b,J,0
        for j in range(J):
            yield b,j,1
            yield b,j,2


def inputs(b,j,s,n=N,rep=REPS,pilot=False):
    if pilot:
        ka,kb=5610040,5610050
    else:
        ka,kb=5612000,5613000
    c=contexts(rng([ka+b,j]).standard_normal((n,10)))
    z=rng([kb+b,j]).standard_normal((n,rep,7))
    return weights(b,j,SCALES[s],pilot),weights((b+1)%6,j+100,SCALES[s],pilot),c,z


def secant(w,c,z,u,h=1.):
    lo,hi=[score(w,c.assemble(Q(c.p[:,None]*F(t*u))),c.y) for t in (-h,h)]
    return linear((lo+hi)*.5,u*((hi-lo)/(2*h))[:,None],z,.5)


def forecasts(w,other,c,z):
    a,b,r,_=anchor(w,c)
    k=.5
    yield 'A',PRICE,linear(a,b,z,k,c.y<r)
    for v in (0,.25,.75,1.,1.5,2.,3.,5.):
        yield 'A'+str(v),PRICE,linear(a,b,z,v,c.y<r)
    yield 'roll',PRICE,linear(a,np.roll(b,1,axis=1),z,k,c.y<r)
    x,g,rv,_=anchor(other,c)
    yield 'donor',PRICE,linear(x,g,z,k,c.y<rv)
    idx=np.abs(b).argmax(1)
    solo=np.zeros_like(b)
    solo[c.i,idx]=b[c.i,idx]
    yield 'one',PRICE,linear(a,solo,z,k,c.y<r,np.sqrt(np.maximum(0.,1.25*norm(b)**2-norm(solo)**2)))
    yield 'zmean',(0,164),(np.zeros(c.n),z.mean(2))
    yield 'umax',(0,164),(np.zeros(c.n),F(z.max(2))**7-.5)
    yield 'sec',(2*FWD+180,192),secant(w,c,z,np.ones_like(b)/np.sqrt(7))
    u=b/np.maximum(norm(b),1.e-100)[:,None]
    yield 'line',(ADJ+2*FWD+360,192),secant(w,c,z,u)
    for v in (0,k,1.):
        yield 'sign'+str(v),(2*ADJ+100,240),signsplit(w,c,z,v)
    a2,b2,d2=axes(w,c)
    yield 'axes',(15*FWD+700,192),linear(a2+d2.sum(1),b2,z,k)
    yield 'quad',(15*FWD+5500,360),polynomial(a2,b2,d2,z)
    ms,ds=spline(w,c,z,KNOTS)
    yield 'curve',(50*FWD+29000,420),(ms,ds)
    for name,bins,depth in [('R7',1,1),('R28',4,1),('R84',2,2)]:
        n=7*bins*(6 if depth==2 else 1)
        for mode,(m,d) in ranks(w,c,z,k,bins,depth):
            price=(n*(ADJ+200),340)
            if mode=='simple':
                price=(n*(FWD+150),195)
            yield name+'_'+mode,price,(m,d)
            if name=='R28' and mode=='all':
                yield 'blend',(price[0]+50*FWD+29000,760),(.5*(ms+m),.5*(ds+d))


def packed(w,other,c,z):
    out={}
    h=hashlib.sha256()
    for key,cost,(m,d) in forecasts(w,other,c,z):
        assert key not in out
        assert np.isfinite(m).all() and np.isfinite(d).all(),key
        out[key]=(cost,m,d)
        h.update(key.encode())
        h.update(np.ascontiguousarray(m))
        h.update(np.ascontiguousarray(d))
    return out,h.hexdigest()
