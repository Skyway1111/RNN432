"""Warm per-model timings with cached and freshly constructed inputs."""
from time import perf_counter_ns,process_time_ns
from az.estimators.strata import estimate
from transfer import rotate,BILL
from risk import *


def prepare(x):
    c=contexts(x)
    n=c.n
    t=c.free
    p=c.p[:,None]
    z=Q(F(x[c.i[:,None],t])/p)
    low=Q(.5*p)
    m=c.assemble(np.broadcast_to(low,t.shape))
    delta=np.zeros_like(x)
    zz=np.zeros_like(x)
    delta[c.i[:,None],t]=p*np.exp(.5*low**2)
    zz[c.i[:,None],t]=z
    args=(*map(np.ascontiguousarray,[m.T,delta.T,zz.T]),c.y.astype(np.int32))
    return c,z,args


@cache
def kernel():
    f=ct.CDLL(str(DIR/'.tmp/native.so')).residual
    f.restype=None
    f.argtypes=[ct.c_int]+[ct.c_void_p]*8
    return f


def native(w,args):
    n=len(args[-1])
    assert n%32==0
    a,d=np.empty((2,n))
    beta=np.empty((10,n))
    kernel()(n,*[u.ctypes.data for u in (w,*args,a,beta,d)])
    return a,beta.T,d


def verify():
    mx=np.zeros(3)
    for b in range(6):
        x=rng(5617100+b).standard_normal((4096,10))
        w=weights(b,7,.004,True)
        c,z,args=prepare(x)
        a,beta,d=native(w,args)
        a0,b0,rv,_=anchor(w,c)
        _,d0=linear(a0,b0,z[:,None,:],.5)
        err=[np.max(abs(a-a0)),np.max(abs(np.take_along_axis(beta,c.free,axis=1)-b0)),np.max(abs(d-d0[:,0]))]
        mx=np.maximum(mx,err)
    assert mx.max()<1e-8,mx
    print('Independent native FP64 parity on 24576, max error a,beta,D',mx)


def micros(fn,loops=9):
    fn()
    data=[]
    for k in range(loops):
        t=perf_counter_ns(); cpu=process_time_ns()
        fn()
        data.append(((perf_counter_ns()-t)*1e-3,(process_time_ns()-cpu)*1e-3))
    return np.array(data)


def bench():
    verify()
    r=rng(5617200)
    print('Warm wall microseconds/model (median, p10, p90), median CPU us, six bases x nine repeats.')
    print('Fresh includes Gaussian generation. Cached excludes model-independent coordinate transforms, not anchor forward/reverse.')
    for budget in BUDGETS:
        n0=budget//FWD
        na=budget//(ADJ+FWD+192)
        nq=budget//BILL
        nr=budget//(sum(COSTS['R28'])+FWD)
        ns=budget//(sum(COSTS['curve'])+FWD)
        nb=budget//(sum(COSTS['blend'])+FWD)
        print('Budget',budget,'counts iid A light2 R28 curve blend',n0,na,nq,nr,ns,nb)
        x=r.standard_normal((n0,10))
        pad=lambda n:((n+31)//32)*32
        u=x[:pad(na)]
        c,z,args=prepare(u)
        cc,zz,_=prepare(x[:nq])
        data={}
        for b in range(6):
            w=weights(b,0,.002,True)
            def ctrl(raw):
                _,_,feed=prepare(raw)
                h=accepted(w,raw)
                return np.mean((h-.5*native(w,feed)[2])[:na])
            def cheap():
                return (accepted(w,x[:nq])-rotate(w,cc,zz)).mean()
            def full_model(n,tags):
                C,Z,_=prepare(x[:n])
                v=sum(METHODS[t](w,C,Z[:,None,:])[1][:,0] for t in tags)/len(tags)
                return np.mean(accepted(w,x[:n])-.75*v)
            jobs={'iid fresh':lambda:accepted(w,r.standard_normal((n0,10))).mean(),
                  'iid cached':lambda:accepted(w,x).mean(),
                  'A native fresh':lambda:ctrl(r.standard_normal((pad(na),10))),
                  'A native cached':lambda:np.mean((accepted(w,u)-.5*native(w,args)[2])[:na]),
                  'A adjoint only':lambda:native(w,args),
                  'A numpy cached':lambda:np.mean((accepted(w,u)-.5*A(w,c,z[:,None,:])[1][:,0])[:na]),
                  'light2 cached x,z':cheap,'R28 banked x':lambda:full_model(nr,['R28']),
                  'curve banked x':lambda:full_model(ns,['curve']),
                  'blend banked x':lambda:full_model(nb,['R28','curve']),
                  'switch grid':lambda:estimate(w,budget,rule='switch'),
                  'mass grid':lambda:estimate(w,budget,rule='mass')}
            for name,fn in jobs.items():
                data.setdefault(name,[]).append(micros(fn))
        for key,samples in data.items():
            wall,cpu=np.concatenate(samples).T
            print(f'{key:20s} {np.median(wall):9.3f} {np.quantile(wall,.1):9.3f} {np.quantile(wall,.9):9.3f} {np.median(cpu):9.3f}')


if __name__=='__main__':
    bench()
