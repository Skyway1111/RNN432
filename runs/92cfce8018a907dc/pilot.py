import sys
from time import process_time
from adjoint import *

def measure(Y,q):
    m,d=q
    v=Y.var(axis=1,ddof=1).mean()
    a=Y.mean(1)
    dv=d.var(axis=1,ddof=1).mean()
    cov=((Y-a[:,None])*d).sum(1).mean()/(Y.shape[1]-1)
    return np.array([v,dv,cov,np.mean(m-a),np.mean((m-a)**2)-v/Y.shape[1],d.mean(),np.mean(Y)])

def display(t):
    v,d,c,e,m,b,p=t
    return ' '.join(f'{x:8.4f}' for x in [(2*c-d)/v,c*c/(v*d),c/d,e,m,b,v,d,c,p])

def test(w,c,z,extra=None):
    a,b,r,_=anchor(w,c)
    y,l=panel(w,c.inputs(z))
    Y=(y==l).astype(float)
    out={}
    def save(name,q):
        out[name] = measure(Y,q)
    if extra:
        for name,q in extra(w,c,z):
            save(name,q)
    else:
        for k in [0,.25,.5,.75,1,1.5,2.,3.,5.]:
            save(f'A{k}', linear(a,b,z,k))
        for k in [0,.5,1.,1.5]:
            save(f'S{k}',signsplit(w,c,z,k))
        for k in [0,.5,1.]:
            save(f'R{k}',fourth(w,c,z,k))
        U=F(z)
        for name,d in (('mean',z.mean(2)), ('max',U.max(2)**7-.5),('first',z[:,:,0])):
            save(name,(np.zeros(c.n),d))
    return out

def run(n,rep,extra=None,count=6):
    ts=process_time()
    results=[]
    for b in range(count):
        c=contexts(rng(5610020+b).standard_normal((n,10)))
        z=rng(5610030+b).standard_normal((n,rep,7))
        for s in (.002,.004):
            out=test(weights(b,0,s,True),c,z,extra)
            results.append(out)
            k=next(iter(out))
            print(f'{BASES[b]} {s} {k}',display(out[k]))
    print(f'{n=} {rep=} {count=} pilot CPU={process_time()-ts:.3f}')
    print('method          fixed   oracle    coef     bias      mse     ctr    VarY    VarH     cov      p')
    for name in results[0]:
        t=np.mean([r[name] for r in results],axis=0)
        print(f'{name:13s}',display(t))

if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
