"""Independent numerical integration on a small subset, no C++ path sharing."""
from itertools import product
from scipy.special import roots_legendre
from project import *
from independent import positive, quad, bins

def laws(ctx):
    A,B,U=ctx[3:]
    lo=bins(-9.,U)
    top=[]
    q=np.linspace(0,1,9)
    for a,b,v in ((U,B,q*(2-q)),(B,A,np.sin(np.pi*q/2)**2),(A,9.,q*q)):
        knots=np.r_[a,ndtri(ndtr(a)+(ndtr(b)-ndtr(a))*v[1:-1]),b]
        blocks=[]
        for i in [0,4]:
            rows=[]
            for l,r in zip(knots[i:i+4],knots[i+1:i+5]):
                x,w=quad(l,r)
                mu=x@w/w.sum()
                sd=np.sqrt((x-mu)**2@w/w.sum())
                rows.append([l,r,mu,sd,w.sum(),w.sum()])
            y=np.array(rows)
            y[:,-1]/=y[:,-1].sum()
            blocks.append(y)
        top.append(blocks)
    return lo,top

def evaluate(w,ctx):
    i,j,k=map(int,ctx[:3])
    a,b,u=ctx[3:]
    Wi=w[:16]; R=w[16:272].reshape(16,16); O=w[272:].reshape(10,16)
    lo,top=laws(ctx)
    def advance(h,prev,law,x):
        v=np.zeros(57)
        if law is not None:
            x=law[:,-1]@law[:,2]
            j=1+8*len(prev)
            v[j:j+8]=np.stack([law[:,2]-x,law[:,3]],1).ravel()
            prev=prev+[law]
        v[0]=x
        return np.stack([positive(row,prev)[0] for row in R@h+Wi[:,None]*v]),prev
    def start(t,q):
        fixed=a if t==i else b if t==j else u
        if t<2 or u<=0:
            h=np.zeros((16,57)); prior=[]
            for _ in range(t): h,prior=advance(h,prior,lo,0.)
            h,prior=advance(h,prior,None,fixed)
            yield 1.,h,prior
            return
        modes=[]
        for bit in [0,1]:
            l=lo.copy()
            l[np.arange(4)//2!=bit,-1]=0.
            prob=l[:,-1].sum()
            l[:,-1]/=prob
            modes.append((prob,l))
        # Directly enumerate groups by first positive index, including "none".
        for r in range(t+1):
            known=[0]*r+([1] if r<t else [])
            prob=np.prod([modes[m][0] for m in known])
            keep=[modes[m][1] for m in known]+[lo]*(t-len(known))
            joint=np.zeros((16,57))
            for free in product([0,1],repeat=t-len(known)):
                h=np.zeros((16,57)); prior=[]
                weight=np.prod([modes[m][0] for m in free])
                for v in known+list(free): h,prior=advance(h,prior,modes[v][1],0.)
                h,_=advance(h,prior,None,fixed)
                joint[:,0]+=weight*h[:,0]
                for l in range(t):
                    sl=slice(1+8*l,9+8*l)
                    values=h[:,sl].reshape(16,4,2).copy()
                    values[:,:,0]+=h[:,0,None]
                    ratio=np.divide(prior[l][:,-1],keep[l][:,-1],out=np.zeros(4),where=keep[l][:,-1]>0)
                    values*=weight*ratio[None,:,None]
                    joint[:,sl]+=values.reshape(16,8)
            joint[:,1:1+8*t:2]-=joint[:,0,None]
            yield prob,joint,keep
    def win(h,y,l):
        z=O@h
        order=[v for v in np.argsort(-z[:,0]) if v!=y]
        rival=z[order[0]].copy()
        for v in order[1:]: rival+=positive(z[v]-rival,l)[0]
        return positive(z[y]-rival,l)[1]
    p=np.zeros((2,7,3))
    for slot,q in enumerate(sorted(set(range(10))-{i,j,k})):
        t=min(i,j,q)
        for prob,h,l in start(t,q):
            for n in range(t+1,k):
                h,l=advance(h,l,None if n in (i,j,q) else lo,a if n==i else b if n==j else u)
            offset=1+8*len(l)
            for group,y in enumerate((j,k,i)):
                states=[]
                probs=np.array([np.sum(v[:,4]) for v in top[group]])
                probs/=probs.sum()
                for law in top[group]:
                    z,prior=advance(h,l,law,0.)
                    for n in range(k+1,10):
                        z,prior=advance(z,prior,None if n==q else lo,u)
                    states.append((z,prior))
                mean=sum(m*z for m,(z,_) in zip(probs,states))
                for mass,(z,prior) in zip(probs,states):
                    p[0,slot,group]+=prob*mass*win(z,y,prior)
                    collapsed=mean.copy()
                    collapsed[:,0]=z[:,0]
                    collapsed[:,offset:offset+8]=z[:,offset:offset+8]
                    p[1,slot,group]+=prob*mass*win(collapsed,y,prior)
    return p

def check(short=False):
    start=time.perf_counter()
    largest=0.
    cells=0
    for t in range(1 if short else 6):
        g=rng(5456100+t)
        w=read_model(t)+SCALES[t%2]*g.normal(size=432)
        c=np.array([[3,6,9,1.2,.8,.55],[5,2,7,1.1,.08,-.25],[4,5,6,1.3,1.05,.8],contexts(g,1)[0]])
        if short: c=c[:1]
        p,_,q,_,_=paired(w,c)
        r=np.stack([evaluate(w,cc) for cc in c],axis=1)
        err=abs(np.stack([p,q])-r)
        print('independent quadrature',NETS[t],p.size,'cells, max error by pair and collapsed',err.max((1,2,3)),'elapsed',round(time.perf_counter()-start,2))
        largest=max(largest,err.max())
        cells+=p.size
        assert largest<2e-7
    print('total cells per method',cells,'max abs',largest)

if __name__=='__main__': check(len(sys.argv)>1)
