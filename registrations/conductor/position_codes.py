from rhythm import *
from functools import partial
from copy import deepcopy
from az.response import rates
from time import perf_counter
from itertools import product
import os

ages=(128,256,512,768,1024,1536,2048)
after=(1,16,64,256,512,1024)
codes0=np.array([[1 if c=='+' else -1 for c in string] for string in
 ['+++-----++','+---+++--+','+--++-++--','+-+--+-++-','+-+-+-+-+-']],float)
names=('N','I','k1','k2','k3','k4','k5','B')
BODIES=('same','R','a','N','sham')
def setup(s):
    g=np.random.default_rng(8000000+s)
    rows=np.array([np.roll(b,g.integers(10)) for b in codes0])
    rand=basis_codes()[g.integers(126)]
    b=np.vstack([rows,rand])
    # E norm^2 of centered label = .1 on all group lessons and smoothing.
    I=np.eye(10)
    T=np.stack([I,I/3+np.full_like(I,1/15),*[teacher(q,1.) for q in b]])
    np.testing.assert_allclose(T.sum(2),1.)
    np.testing.assert_allclose(T.sum(1),1.)
    np.testing.assert_allclose(np.linalg.norm(T[1:]-.1,axis=(1,2)),1.)
    assert (b.sum(1)==0).all()
    np.testing.assert_array_equal(power(b[:5].T).argmax(0),np.arange(5))
    return b,T
def predictions(seeds,kw=None,block=16,stops=ages):
    if kw is None:kw=dict(noise=1.,order=2)
    b,tr=map(np.stack,zip(*(setup(s) for s in seeds)))
    init=np.stack([zoo.flat(zoo.initialize(s)) for s in seeds])
    x=np.repeat(init,len(names),axis=0)
    tc=t.from_numpy(tr.reshape(-1,n,n))
    v=simulate(x,(d,n),stops,block,teacher=tc,**kw)
    return v.reshape(len(seeds),len(names),len(stops),432)
def prepare(seed):
    return seed,zoo.initialize(seed)
def coded(job,T,stops=ages,verify=False):
    s,model=job
    models=[zoo.training(deepcopy(model)) for _ in T]
    tg=t.from_numpy(T).float()
    rng=t.Generator().manual_seed(s+1000000)
    out=[]
    if verify:ref=zoo.training(deepcopy(model))
    for i in range(1,stops[-1]+1):
        x=t.randn(1024,n,generator=rng)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        for k,v in enumerate(models):
            zoo.update(v,x,tg[k,y] if k else y)
        if verify:
            zoo.update(ref,x,y)
            if i in stops:np.testing.assert_array_equal(zoo.snapshot(ref),zoo.snapshot(models[0]))
        if i in stops:out.append(np.stack([zoo.flat(net) for net,_,_ in models]))
    return np.stack(out,1)
def restart(model,vector,age):
    net=deepcopy(model)
    t.nn.utils.vector_to_parameters(t.from_numpy(vector.copy()).float(),net.parameters())
    opt=t.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001)
    clock=t.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1.,(age+i)/16384)*max(.01,.01**(2*(age+i)/2**20)))
    return net,opt,clock
def shuffle(v):
    # Crossing input and recurrence while discarding the old readout.
    x=v[2:7].copy()
    rows=[x.copy() for _ in BODIES]
    alt=np.roll(x,-2,axis=0)
    rows[1][:,:16]=alt[:,:16]
    rows[2][:,16:272]=alt[:,16:272]
    rows[3][:,16:272]=v[0,16:272]
    rows[4][:,:16]=v[0,:16]
    out=np.stack(rows)
    out[...,272:]=0.
    return out
def restored(job,v,age=1024,stops=after,verify=False):
    s,model=job
    # Common native task, clear output layer and all optimizer history.
    z=v.copy()
    z[:,272:]=0
    branches=[restart(model,row,age) for row in z]
    if verify:
        for q,row in zip(branches,z):
            np.testing.assert_array_equal(zoo.flat(q[0]),row)
            assert not len(q[1].state)
    saved=[]
    rng=t.Generator().manual_seed(s+2000000)
    rate=rates(16,age,stops[-1])
    for i in range(1,stops[-1]+1):
        x=t.randn(1024,10,generator=rng)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        for net in branches:
            if verify:assert abs(net[1].param_groups[0]['lr']-rate[i-1])<1e-13
            zoo.update(net,x,y)
        if i in stops:
            new=np.stack([zoo.flat(q[0]) for q in branches])
            if verify and i==1:
                np.testing.assert_array_equal(new[:,:272],(z[:,:272].astype('f')*np.float32(1-.001*rate[0])).astype(float))
            saved.append(new)
    return np.stack(saved,1)
def actual(job,verify=False,stops=ages,suffix=after):
    s,net=job
    b,T=setup(s)
    a=coded(job,T,stops,verify)
    mid=stops.index(1024) if 1024 in stops else -1
    r=restored(job,a[:,mid],stops[mid],suffix,verify)
    return b,a,r
def gauge_signal(p,x,analytic=False):
    w=field.unpack(p,16,10)
    if analytic:
        h=propagate(w,'first',True)
        C=deterministic(w,np.stack([v[2] for v in h])[:,None])
        sd=np.sqrt(np.maximum(np.diag(h[-1][1]),0))
        P=np.mean([v[2] for v in h[-4:]],0)
    else:
        m,H=masks(w,x)
        P=m[-4:].mean((0,1))
        c=H-H.mean(0)
        C=x.T@c/len(x)
        sd=c.std(axis=0)
    A=C/np.where(sd==0,1,sd)
    raw=power(A).sum(1)
    def spectrum(V):
        eig=np.linalg.eigvals(V)
        return np.array([max([0.,*abs(eig[abs(np.abs(np.angle(eig))*5/np.pi-k)<.5])]) for k in range(6)])
    return raw/max(1e-20,raw.sum()),spectrum(w.Wh*P[:,None]),spectrum(w.Wh)
def smoke(long=False):
    st=process_time()
    stops=(256,512,1024,2048) if long else (16,32)
    suffix=(1,16,64,256,1024) if long else (1,16)
    b,a,r=actual(prepare(14),verify=True,stops=stops,suffix=suffix)
    v=predictions([14],stops=stops)[0]
    print('tables',b,'shapes',a.shape,r.shape,v.shape,'cpu',process_time()-st)
    x=panel(10,13,866459)
    for title,g in [('actual',a[:,-2]),('forecast',v[:,-2]),('restored',r[:,-1])]:
        print(title)
        for k,p in enumerate(g):
            u,e,o=gauge_signal(p,x,title=='forecast')
            print(k,u.round(2),e.round(2),o.round(2))
    print('agreement on R difference to native',
          (.5+.5*np.sign(a[1:,:,16:272]-a[:1,:,16:272])*np.sign(v[1:,:,16:272]-v[:1,:,16:272])).mean((0,2)))
if __name__=='__main__':smoke('long' in sys.argv)
