"""Independent checks. Intersect each chosen line with every inequality, no hull traversal."""
import sys
from audit import recount
from report import data
from study import *

def direct(w,x,d,step=None):
    n=x.shape[1]+1
    a,r,o=unpack(w,d)
    h=np.zeros((d,len(x)))
    dh=np.zeros_like(h)
    if step is not None: da,dr,do=unpack(step,d)
    for t in x.T:
        z=r@h+np.outer(a,t)
        if step is not None: dh=(dr@h+r@dh+np.outer(da,t))*(z>0)
        h=z.clip(min=0)
    b=r@h
    if step is not None:
        b=b+dr@h+r@dh
        a=a+da
        o=o+do
    return a,b.T,o

def choose(a,b,o,x,pair=False):
    # Intersect affine inequalities for old best/two, last slot.
    n=len(o)
    aa,bb=x.argsort(axis=1)[:,-1:-3:-1].T
    m=x.max(axis=1)[:,None]
    s=x[np.arange(len(x)),bb,None]
    offset=ndtr(s)-ndtr(-m)
    with np.errstate(invalid='ignore',divide='ignore'):
        roots=np.divide(-b,a,out=np.full_like(b,10.),where=a!=0)
    knots=np.column_stack([np.full(len(x),-10.),np.sort(roots.clip(-10,10),axis=1),np.full(len(x),10.)])
    lo=knots[:,:-1]
    hi=knots[:,1:]
    span=b[:,None]+a*(.5*(lo+hi))[:,:,None]>0
    u=(span*b[:,None])@o.T
    v=(span*a)@o.T
    ix=np.arange(len(x))
    G=A=0.
    for target,q in [(aa,1),(bb,-1),(np.full(len(x),n-1),0)]:
        e=u[ix,:,target,None]-u
        f=v[ix,:,target,None]-v
        if pair:
            if q==0: continue
            mask=((aa[:,None]==np.arange(n)) | (bb[:,None]==np.arange(n)))[:,None]
            e=np.where(mask,e,1.)
            f=np.where(mask,f,0.)
        bad=(f==0)&((e<0)|((e==0)&(target[:,None,None]>np.arange(n))))
        root=np.divide(-e,f,out=np.zeros_like(e),where=f!=0)
        l=np.maximum(lo,np.max(root,axis=2,initial=-10.,where=f>0))
        h=np.minimum(hi,np.min(root,axis=2,initial=10.,where=f<0))
        h=np.where(bad.any(2),l,np.maximum(l,h))
        L=(ndtr(np.minimum(h,s))-ndtr(np.minimum(l,s)))
        H=(ndtr(np.maximum(h,m))-ndtr(np.maximum(l,m)))
        allmass=ndtr(h)-ndtr(l)
        G+=.5*q*((H-L)+allmass*offset).sum()
        A+=(H if q==1 else L if q==-1 else allmass-H-L).sum()
    return np.array([G,A])/len(x)

def rotated(g,i,delta,grad):
    # Independent Gram-Schmidt via QR. Signs of selected candidates are applied by the caller.
    d=sz(g)[0]; rr=slice(d,d+d*d)
    base=delta[rr]
    g0=grad[rr]
    f=g0*(base@g0)/(g0@g0)
    basis=np.linalg.qr(np.stack([g0,base],axis=1))[0]
    x=rng(key(g,i,1)).standard_normal((8,d*d))
    dirs=x-x@basis@basis.T
    v=unit(dirs)*np.linalg.norm(base-f)
    out=np.tile(delta,(8,2,1))
    out[:,:,rr]=base+.04*(f-base)+.28*np.stack([v,-v],axis=1)
    np.testing.assert_allclose(directions(g,i,delta,grad)[0],out.reshape(16,-1),atol=1.e-14,rtol=1.e-12)
    return out

def check(g,count,rows,step=16,repeat=False):
    f=data(g,'forecast')
    a=data(g,'repeat' if repeat else 'live')
    d,n=sz(g)
    err=np.zeros(5)
    control=np.zeros(3)
    c=0
    for i in range(count):
        w=raw(g)[0][i,0].astype(float)
        x=draw(g,i,6 if repeat else 3,f['config'][3])
        p=Prefix(w,x[:rows],d)
        dz=a['delta'][i]
        prior=f['steps'][i,0]
        true=p.full(dz)[0]
        cond=p.linear(dz)
        guess=p.linear(prior)
        models=[true,cond,guess,variant(guess,4)]
        out,_=p.sweep([p.base,*models])
        for j in range(rows):
            for k,model in enumerate(models):
                y=recount(p,j,true,model,model[2])
                err[k]=max(err[k],np.max(abs(out[k,j]-y)))
        # Direct inequality check on all 4096 prefixes, across spaced starts.
        if i%step: continue
        base=choose(*direct(w,x,d),x)
        for col,pre in zip(('actual','condL','L','endpoint'),[direct(w+dz,x,d),direct(w,x,d,dz),
                                                           direct(w,x,d,prior),direct(w+prior,x,d)]):
            y=choose(*pre,x)-base
            err[4]=max(err[4],max(abs(y-a['metrics'][i,list(a['keys']).index(col),:2])))
        moves=rotated(g,i,dz,a['grad'][i])
        for t,name in enumerate((0,2,-1)):
            idx,sign=f['selection'][i,name]
            for j in range(2):
                y=choose(*direct(w+moves[idx,j],x,d),x)-base
                control[t]=max(control[t],max(abs(y-a['arms'][i,idx,j,:2])))
        c+=1
    print('all affine pair crossings actual/conditional/forecast/top2, max abs errors across 36 metrics',
          g,repeat,count*rows,err[:4])
    print('inequality intersections G A, primary endpoints, selected L/smooth.25/first max abs, starts',
          c,'x',len(x),err[4],control)
    assert max(*err,*control)<1.e-8

def diffcheck(g,count=4):
    # Differentiate independent exact levels by symmetric perturbations of each separate use.
    d,n=sz(g)
    z=data(g,'live')
    err=[]
    for i in range(count):
        w=raw(g)[0][i,0].astype(float)
        dw=z['delta'][i]
        x=draw(g,i,3,256)
        p=Prefix(w,x,d)
        m=p.linear(dw)
        parts=p.sweep([p.base,p.base,variant(m,3)])[1][1].mean(0)[:8].reshape(2,4)
        a,r,o=unpack(w,d)
        def impulse(u):
            newa,newr,newo=unpack(w+u*dw,d)
            b0=direct(w,x,d)[1]
            # Swap only the last R application. Earlier states are the same as in the base.
            h=np.zeros((len(x),d))
            for t in x.T: h=np.maximum(h@r.T+t[:,None]*a,0)
            hh=np.zeros_like(h)
            for t in x.T: hh=np.maximum(hh@newr.T+t[:,None]*newa,0)
            return np.stack([choose(a,hh@r.T,o,x),choose(a,h@newr.T,o,x),
                             choose(newa,b0,o,x),choose(a,b0,newo,x)],axis=-1)
        eps=1.e-6
        fd=(impulse(eps)-impulse(-eps))/(2*eps)
        err.append(abs(fd-parts))
    print('independent central derivative eps=1e-6, max over 256-row means, G A by prefix,lastR,lastA,readout',np.max(err,axis=0))
    assert np.max(err)<2.e-5

if __name__=='__main__':
    g,count,rows,step=map(int,sys.argv[1:5])
    check(g,count,rows,step,'repeat' in sys.argv)
    if 'repeat' not in sys.argv: diffcheck(g,min(4,count))
