"""Middle size. Negation exchanges the two crossings of the median task."""
from spec import *
from az import median,zoo
from az.native import kernel,INT,I32,F64
from time import process_time
from functools import cache
import sys

ARMS=('N','D','A','B','C','H','DA','DB','AD','BD')
STOPS=(128,256,512,1024,2048,4096)
FLAGS=('-march=native','-ffast-math','-fopenmp-simd','-mprefer-vector-width=512')


@cache
def train():
    return kernel(__file__,'median_train',(INT,INT,INT,INT,I32,F64,F64),*FLAGS)


def begin(seed):
    return zoo.flat(zoo.initialize(seed,(4,3)))


def recipes(arms):
    return np.array([['DNABCH'.index(a) for a in (k[0],k[-1])] for k in arms],dtype=np.int32)


def run(seed,stops=STOPS,mirror=False,arms=ARMS,stream=0):
    rng=np.random.default_rng([seed,stream])
    state=np.zeros((len(arms),3,32))
    state[:,0]=begin(seed)
    if mirror:state[:,0,:4]*=-1
    t=0
    rows=[]
    for goal in stops:
        while t<goal:
            n=min(128,goal-t)
            x=rng.normal(size=(n,3,1024))
            train()(t,n,len(arms),int(mirror),recipes(arms),-x if mirror else x,state)
            t+=n
        rows.append(state.copy())
    return np.stack(rows)


def gate():
    seed=DEV+1430
    fn=train()
    start=process_time()
    z=run(seed,stops=(1,128,512))
    print('median trial sec',process_time()-start,'through 512 x',len(ARMS))
    u=run(seed,stops=(1,128,512),mirror=True)
    u[:,:,:2,:4]*=-1
    np.testing.assert_array_equal(z,u)
    print('negation on input signs and ranks is exact through 512')
    x=np.random.default_rng([seed,0]).normal(size=(1,3,1024))[0].T
    import torch as th
    th.set_num_threads(1)
    net=zoo.initialize(seed,(4,3)).double()
    err=[]
    for j,mode in enumerate('NDABCH'):
        y=x.copy()
        if mode!='N':
            q=x[:512]
            order=(-q).argsort(1)
            i=np.arange(512)
            p,m,t=order.T
            a=q[i,p]-q[i,m]<=q[i,m]-q[i,t]
            targets=dict(D=m,A=p,B=t,C=np.where(a,p,t),H=np.where(a,t,p))
            s=targets[mode]
            z0=q.copy()
            z0[i,m],z0[i,s]=q[i,s],q[i,m]
            y[512:]=z0
        v=net[0](th.tensor(y)[:,:,None])[1][0]
        loss=th.nn.functional.cross_entropy(net[1](v),th.tensor(y.argsort(1)[:,1]))
        g=th.cat([v.flatten() for v in th.autograd.grad(loss,tuple(net.parameters()))]).numpy()
        err.append(np.max(abs(g-10*z[0,j,1])))
    print('max gradient errors vs FP64 stock',err)
    assert max(err)<1.e-12


if __name__=='__main__' and sys.argv[1]=='gate':
    gate()


def receiver(w):
    o=w[...,20:].reshape(w.shape[:-1]+(3,4))
    return np.linalg.norm(o-o.mean(-2,keepdims=True),axis=-2)


def powers(u):
    return np.log(u[...,20:].reshape(u.shape[:-1]+(3,4)).mean(-2)+1.e-12)


def dev():
    n=20
    seeds=DEV+1430+np.arange(n)
    starts=np.stack([begin(int(s)) for s in seeds])
    z=np.stack([run(int(s)) for s in seeds])
    hit=median.integrate(z[:,:,:,0]).accuracy[...,0]
    pol=np.sign(starts[:,:4])
    for j,t in enumerate(STOPS):
        w=z[:,j,:,0]
        v=z[:,j,:,2]
        print(t,'hit',np.round(hit[:,j].mean(0),5),'columns',ARMS)
        for a,b in [('A','B'),('DA','DB'),('AD','BD'),('C','H')]:
            i,k=ARMS.index(a),ARMS.index(b)
            delta=lambda y:y[:,i]-y[:,k]
            y=delta(receiver(w))*pol
            q=delta(powers(v))*pol
            print(a,b,'O signed mean/sd/fraction and log v, hit',np.round([y.mean(),y.std(),(y>0).mean(),q.mean(),q.std(),delta(hit[:,j]).mean()],6))
    print('CPU',process_time())


if __name__=='__main__' and sys.argv[1]=='dev':dev()


@cache
def moments():
    return kernel(__file__,'moments',(INT,INT,INT,F64,F64,F64),*FLAGS)


@cache
def design():
    from scipy.special import ndtri
    from scipy.stats import qmc
    out=[]
    for t in range(128):
        z=ndtri(qmc.Sobol(3,scramble=True,seed=2339500+t).random_base2(11))
        z=np.concatenate((z,-z)).reshape(8,512,3).transpose(0,2,1)
        out.append(np.tile(z,(1,1,2)))
    return np.stack(out)


def forecast(seed,check=False):
    state=np.zeros((4,3,32))
    state[:,0]=begin(seed)
    stats=np.empty_like(state)
    out=[]
    for t,x in enumerate(design()):
        moments()(t*4,4,len(x),x,state,stats)
        if check and not t:
            from az import jumps
            w=field.unpack(begin(seed),4,3)
            def grads(q):
                h,p=field.states(w,q)
                p[np.arange(len(q)),q.argsort(1)[:,1]]-=1
                return jumps.rows(w,q,h,p,h[1:]>0)
            q=x[:,:,:512].transpose(0,2,1).reshape(-1,3)
            g=grads(q)
            for k,key in enumerate('AB'):
                y=grads(mate(q,key))
                ref=np.array([g.mean(0),g.var(0),.5*(g+y).var(0)])
                print('moment error',key,abs(ref-stats[k]).max())
                np.testing.assert_allclose(ref,stats[k],atol=2.e-13,rtol=2.e-10)
        if (t+1)*4 in STOPS:out.append(state.copy())
    return np.stack(out)


if __name__=='__main__' and sys.argv[1]=='check':
    _=moments(),design()
    start=process_time()
    a=forecast(DEV+1431,True)
    b=forecast(DEV+1431)
    np.testing.assert_array_equal(a,b)
    print('exact, CPU',process_time()-start,digest(a))


MEDIAN=2339300


def acquire(which):
    n=32 if which=='repeat' else 192
    seeds=MEDIAN+np.arange(n)
    starts=np.stack([begin(int(s)) for s in seeds])
    if which=='predict':
        put(ROOT/'three_pred.npz',w0=starts,seeds=seeds,steps=STOPS[:3],
            arms=['A','B','scalarA','scalarB'],state=np.stack([forecast(int(s)) for s in seeds]))
        return
    data=[]
    for j,s in enumerate(seeds):
        z=run(int(s),stream=int(which=='repeat'))
        if which=='primary' and j<8:
            u=run(int(s),mirror=True)
            u[:,:,:2,:4]*=-1
            np.testing.assert_array_equal(z,u)
            print('exact mirror through 4096',s)
        data.append(z)
        if (j+1)%16==0:print('trained',j+1,'CPU',round(process_time(),2))
    state=np.stack(data)
    hit=median.integrate(state[:,:,:,0]).accuracy[...,0]
    if which=='primary':
        for j in range(2):
            x=np.random.default_rng([int(seeds[j]),3]).normal(size=(262144,3))
            y=x.argsort(1)[:,1]
            w=state[j,-1,2,0]
            agree=(field.states(field.unpack(w,4,3),x)[1].argmax(1)==y).mean()
            print('accuracy A end integral and independent iid',hit[j,-1,2],agree)
            assert abs(hit[j,-1,2]-agree)<.005
    assert np.isfinite(state).all()
    put(ROOT/f'three_{which}.npz',seeds=seeds,steps=STOPS,arms=ARMS,state=state,hit=hit)


if __name__=='__main__' and sys.argv[1] in ('predict','primary','repeat'):
    acquire(sys.argv[1])
