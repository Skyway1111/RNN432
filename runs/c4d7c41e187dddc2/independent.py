"""Independent NumPy solver for a small number of real conditional distributions."""
from itertools import product
from scipy.special import roots_legendre
from panel import *

X,W=roots_legendre(48)


def quad(l,h):
    x=(l+h)/2+X*((h-l)/2)
    return x,W*((h-l)/2)*np.exp(-x*x/2)


def bins(a,b):
    if a<0<b:
        quant=np.r_[np.linspace(ndtr(a),.5,3),np.linspace(.5,ndtr(b),3)[1:]]
    else:
        quant=np.linspace(ndtr(a),ndtr(b),5)
    knots=np.r_[a,ndtri(quant[1:-1]),b]
    out=[]
    for l,h in zip(knots,knots[1:]):
        x,w=quad(l,h)
        m=w@x/w.sum()
        sd=np.sqrt(w@((x-m)**2)/w.sum())
        out.append([l,h,m,sd,w.sum(),w.sum()])
    v=np.array(out)
    v[:,-1]/=v[:,-1].sum()
    return v


def positive(row,laws):
    # Numerically integrate the conditional projection. The inner integral is a
    # polynomial of degree two in the residual, evaluated by two-node Gauss.
    if not laws:
        return (row if row[0]>0 else np.zeros_like(row)), float(row[0]>0)
    coeff=row[1:1+8*len(laws)].reshape(-1,4,2)
    variance=((coeff**2).sum(2)*np.stack(laws)[:,:,-1]).sum(1)
    j=variance.argmax()
    r=np.sqrt(3*np.delete(variance,j).sum())
    r=0 if r<1e-12 else r
    ans=[]
    for i,(l,h,m,s,mass,p) in enumerate(laws[j]):
        a=row[0]+coeff[j,i,0]
        b=coeff[j,i,1]
        z=a+b*(np.array([l,h])-m)/s
        if min(z)>=r and max(z)>0:
            ans.append([1,a,b,1])
            continue
        if max(z)<=-r:
            ans.append([0,0,0,0])
            continue
        knots=np.r_[l,h]
        if b:
            roots=m+s*(np.array([-r,r])-a)/b
            knots=np.unique(np.r_[knots,roots[(roots>l)&(roots<h)]])
        vals=np.zeros(4)
        for u,v in zip(knots,knots[1:]):
            x,w=quad(u,v)
            t=(x-m)/s
            y=a+b*t
            if r:
                start=np.clip(-y/r,-1,1)
                prob=(1-start)/2
                v1=(1+start)/2-prob/np.sqrt(3)
                v2=(1+start)/2+prob/np.sqrt(3)
                y1,y2=y+r*v1,y+r*v2
                value=prob*(y1+y2)/2
                gain=np.where(start==-1,1,1.5*prob*(y1*v1+y2*v2)/r)
            else:
                prob=gain=1.*(y>0)
                value=np.maximum(0,y)
            vals+=np.array([prob,value,value*t,gain])@w/mass
        ans.append(vals)
    prob,mean,_,gain=laws[j][:,-1]@np.array(ans)
    z=row*gain
    z[0]=mean
    z[1+j*8:1+(j+1)*8]=np.array(ans)[:,1:3].ravel()-np.tile([mean,0],4)
    return z,prob


def evaluate(w,c):
    i,j,k=map(int,c[:3])
    a,b,u=c[3:]
    A=w[:16]; R=w[16:272].reshape(16,16); O=w[272:].reshape(10,16)
    lo=bins(-9.,u)
    bands=np.array([u,b,a,9.])
    probs=np.diff(ndtr(bands))/ndtr(-u)
    top=[bins(l,h) for l,h in zip(bands,bands[1:])]
    def advance(h,laws,t,law):
        x=np.zeros(57)
        if law is None:
            x[0]=a if t==i else b if t==j else u
        else:
            x[0]=law[:,-1]@law[:,2]
            x[1+len(laws)*8:9+len(laws)*8]=np.stack([law[:,2]-x[0],law[:,3]],1).ravel()
            laws.append(law)
        new,gate=zip(*(positive(row,laws) for row in R@h+A[:,None]*x))
        return np.stack(new),np.array(gate)
    estimates=[]
    gate=np.zeros((10,16))
    for q in sorted(set(range(10))-{i,j,k}):
        p=min(i,j,q)
        split=p>=2 and u>0
        joint=np.zeros((16,57))
        for seq in product([0,1],repeat=p if split else 0):
            h=np.zeros_like(joint)
            laws=[]
            mass=1.
            for t in range(p):
                l=lo.copy()
                if split:
                    l[np.arange(4)//2!=seq[t],-1]=0
                    mass*=l[:,-1].sum()
                    l[:,-1]/=l[:,-1].sum()
                laws.append(l)
            prev=[]
            for t in range(p+1):
                h,on=advance(h,prev,t,laws[t] if t<p else None)
                gate[t]+=mass*on/7
            joint[:,0]+=mass*h[:,0]
            for t,law in enumerate(laws):
                sl=slice(1+8*t,9+8*t)
                view=h[:,sl].reshape(16,4,2).copy()
                view[:,:,0]+=h[:,0,None]
                view*=mass*(law[:,-1]/lo[:,-1])[None,:,None]
                joint[:,sl]+=view.reshape(16,8)
        joint[:,1:1+8*p:2]-=joint[:,0,None]
        for band in range(3):
            h=joint.copy()
            laws=[lo]*p
            for t in range(p+1,10):
                law=None if t in (i,j,q) else top[band] if t==k else lo
                h,on=advance(h,laws,t,law)
                gate[t]+=probs[band]*on/7
            val=O@h
            y=(j,k,i)[band]
            candidates=[r for r in np.argsort(-val[:,0]) if r!=y]
            best=val[candidates[0]].copy()
            for r in candidates[1:]:
                best+=positive(val[r]-best,laws)[0]
            estimates.append(positive(val[y]-best,laws)[1])
    return np.array(estimates).reshape(7,3),gate.ravel()


def check(quick=False):
    gen=rng(5409900)
    for b in range(1 if quick else 6):
        w=read_model(b)+.004*gen.normal(size=432)
        c=np.vstack([[3,4,9,1.3,.52,.45],[5,2,6,.9,.1,-.27],contexts(gen,1)])
        p,g,_=solve(w,c,MAIN)
        q,a=[np.stack(v) for v in zip(*(evaluate(w,row) for row in c))]
        err=max(abs(p-q).max(),abs(a-g).max())
        print("independent projection",NETS[b],"strata",p.size,"max decision/gate difference",abs(p-q).max(),abs(a-g).max())
        assert err<2e-7


if __name__=="__main__":
    check(len(sys.argv)>2)
