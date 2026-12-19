"""Independent stock checks and development-only trajectory pilots."""
import sys
from train import *
from az import zoo


def check():
    for s in range(5):
        np.testing.assert_array_equal(init(s,1)[0,0],field.pack(zoo.checkpoint(s,0)))
    sched = zoo.training(initialize(DEV))[2]
    rates = np.fromiter((sched.base_lrs[0]*sched.lr_lambdas[0](t) for t in range(END)),dtype='f')
    np.testing.assert_array_equal(LR,rates)
    assert len(GRID)==len(set(GRID)) and tuple(sorted(GRID))==GRID
    ids = sites(init(DEV,96)[:,0])
    assert all(len(np.unique(p))==4 for p in ids)
    print('5 archive initializations and',len(rates),'rates identical to az.zoo, grid',len(GRID), 'sites ok')


def oracle(w,x,arm='N',fp64=True):
    net = initialize(DEV)
    dtype = th.double if fp64 else th.float32
    net.to(dtype)
    th.nn.utils.vector_to_parameters(th.tensor(w,dtype=dtype),net.parameters())
    x = th.as_tensor(x,dtype=dtype)
    y,m = x.sort(dim=1,stable=True).indices[:,-2:].T
    h = net[0](x[...,None])[1][0]
    logits = net[1](h)
    target = y
    if arm in TEACH:
        hi,lo = divmod(TEACH[arm],10)
        take = ((m==hi)&(y==lo))|((m==lo)&(y==hi))
        target = th.eye(10,dtype=dtype)[y]
        target[take] = 0.
        target[take,hi] = target[take,lo] = .5
    loss = th.nn.functional.cross_entropy(logits,target)
    return th.cat([g.flatten() for g in th.autograd.grad(loss,tuple(net.parameters()))]).numpy()


def stock(tr):
    rng = np.random.default_rng(DEV+10)
    x = rng.normal(size=(2,1024,10)).astype('f')
    x[0,:5] = np.arange(-2,3)[:,None]
    for t in (0,1024,4096,CUT,STOP,END):
        w = np.stack([field.pack(zoo.checkpoint(i,t*1024)) for i in range(2)]).astype('f')
        got = grad(tr.kernel,th.tensor(x,device='cuda'),
                   th.tensor(w.repeat(tr.a,axis=0),device='cuda'),tr.label).cpu().numpy().reshape(2,tr.a,-1)
        err = []
        for i in range(2):
            for arm in ('N',*TEACH):
                g = got[i,ARMS.index(arm)]
                ref = [oracle(w[i],x[i],arm,f64) for f64 in (False,True)]
                err.append([np.linalg.norm(g-r)/np.linalg.norm(r) for r in ref])
                for j,a in enumerate(ARMS):
                    if arm=='N' and a not in TEACH:
                        np.testing.assert_array_equal(got[i,j],g)
        print('age',t,'max relative gradient vs stock CPU FP32 / FP64 incl ties',np.max(err,axis=0))
        assert np.max(err)<(.0001 if t==0 else .05)


def adam(tr):
    s = init(DEV+50,tr.n)
    ids = sites(s[:,0])
    for t in (0,1,CUT,16383,16384,STOP,524288,END-1):
        tr.start(s,t,DEV+500+t%177,ids)
        tr.advance(1)
        g = tr.w.grad.cpu().numpy().reshape(tr.n,tr.a,-1).astype(float)
        w = s[:,:1].astype(float)
        m = .9*s[:,1:2]+.1*g
        q = .999*s[:,2:]+.001*g*g
        v = w*(1-.001*float(LR[t]))
        p = v-float(LR[t])*m/(1-.9**(t+1))/(np.sqrt(q/(1-.999**(t+1)))+1e-8)
        coins = tr.coin.cpu().numpy()
        for i,(c,j,k,r) in enumerate(ids):
            for l,src in enumerate((j,k,c)):
                dest = 16+16*c+src
                other = 16+16*r+(r if src==c else src)
                delta = v[i,0,dest]-p[i,1+l,dest]
                p[i,1+l,dest] += delta
                p[i,4+l,dest] += delta*coins[i,l]
                p[i,7+l,other] = v[i,0,other]
                if l<2:
                    p[i,13,dest] += delta
                    p[i,14+l,dest] += .5*delta
        err = np.max(np.abs(tr.state()-np.stack((p,m,q),2)),axis=(0,1,3))
        print('max abs W m v vs FP64 Adam/edits',t,err)
        assert max(err)<2e-6


def native():
    start = init(DEV+40,2)
    chain = Chain(2)
    chain.start(start,0,DEV+41)
    cpu = [zoo.training(initialize(DEV+40+i)) for i in range(2)]
    draws = []
    for t in range(256):
        chain.advance(1)
        x = chain.x.cpu()
        draws.append(x.numpy().copy())
        for st,v in zip(cpu,x):
            zoo.update(st,v,v.sort(dim=1,stable=True).indices[:,-2])
        if t+1 in (1,2,8,32,64,128,256):
            diff = chain.state()[:,0]-np.stack([zoo.snapshot(st) for st in cpu])
            print('unbroken native',t+1,'max |W m v − stock CPU FP32|',abs(diff).max(axis=(0,2)))
            assert np.max(abs(diff[:,0]))<.001
    draws = np.stack(draws).astype(float)
    print('draws per start mean SD corr',draws.size//2,draws.mean(),draws.std(),np.corrcoef(draws.transpose(1,0,2,3).reshape(2,-1))[0,1])
    reference = chain.state()
    chain.start(start,0,DEV+41)
    chain.advance(len(draws))
    np.testing.assert_array_equal(reference,chain.state())
    print('native replay all 256 updates identical')


def pilot(n):
    first = DEV+100
    tr = Chain(n)
    tr.start(init(first,n),0,DEV+300)
    start = monotonic()
    cut = tr.frames([4096,CUT])['state'][:,0]
    print('initial dev prefix',n,monotonic()-start)
    idx = sites(cut[:,0])
    pair = Chain(n,ARMS,True)
    pair.start(cut,CUT,DEV+301,idx)
    start = monotonic()
    out = pair.frames(ACTIVE)
    print('pilot active seconds and us/model/update',monotonic()-start,(monotonic()-start)*1e6/n/len(ARMS)/(STOP-CUT))
    tr.start(cut,CUT,DEV+301)
    native = tr.frames(ACTIVE)
    np.testing.assert_array_equal(native['x'],out['x'])
    np.testing.assert_array_equal(native['state'][:,0],out['state'][:,0])
    np.testing.assert_array_equal(native['w'][:,0],out['w'][:,0])
    print('native arm, probes and Adam exact solo to 65536',digest(out['w']))
    np.savez(CACHE/'dev.npz',cut=cut,ids=idx,**out)
    for count in [GROUP,2*GROUP]:
        tr = Chain(count)
        tr.start(init(DEV+500,count),0,DEV+900)
        tr.advance(256)
        start = monotonic()
        tr.advance(4096)
        dt = monotonic()-start
        print('n',count,'seconds',dt,'us/model/update',dt*1e6/count/4096)
    resources()


if __name__=='__main__':
    task = sys.argv[1]
    if task=='check':
        check()
    elif task=='gpu':
        pair = Chain(2,ARMS,True)
        stock(pair)
        adam(pair)
        native()
        resources()
    elif task=='dev':
        pilot(int(sys.argv[2]))
    else:
        raise ValueError(task)
