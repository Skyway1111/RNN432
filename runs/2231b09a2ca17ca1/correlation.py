"""Randomize which half supplies each group of the update, preserving every coordinate law."""
from time import process_time
from cohort import *
from paired import Table

TYPES=('global','row','column','entry')
GROUPS=np.arange(432)
MAPS=dict(zip(TYPES,(GROUPS*0,GROUPS//16,GROUPS%16,GROUPS)))
STEPS=(128,256,512,1024,2048,4096,8192,16384,32768,65536)


def energy(state,age,rng):
    from response import rows,gram,linear
    w=unpack(state[0])
    x=rng.normal(size=(4096,10))
    g=rows(w,x)
    h=rows(w,mate(x,'C'))
    gram0=lambda u:.5*(u.T@u)/len(x)
    shared,extra=gram0(g+h),gram0(g-h)
    P=linear.scale(state[2].astype(float),age)**2
    PHP=gram(w,rng.normal(size=(2048,10)))*P[:,None]*P
    matrices=np.stack([shared+extra*(m[:,None]==m[None]) for m in MAPS.values()])
    np.testing.assert_allclose(matrices[0],(g.T@g+h.T@h)/len(x),atol=1.e-10,rtol=1.e-9)
    for k in matrices[1:]:np.testing.assert_array_equal(k.diagonal(),matrices[0].diagonal())
    all_k=np.concatenate((matrices,shared[None]))
    power=PHP*all_k
    return np.stack([power[:,b,b].sum((1,2)) for b in
                     (slice(None),slice(16),slice(16,272),slice(272,None))],1)


def forecast():
    d=load(ROOT/'prefix.npz')
    out=[]
    for i,steps in enumerate(d['state'][:32]):
        out.append([energy(x,t,np.random.default_rng([2337300+i,t])) for t,x in zip(LOCAL,steps)])
        if (i+1)%8==0:print('energy',i+1,round(process_time(),3))
    put(ROOT/'corr_energy.npz',trace=np.stack(out),steps=LOCAL,arms=np.array(TYPES+('C',)))


def summary():
    d=load(ROOT/'corr_energy.npz')
    v=d['trace']
    q=v/v[:,:,:1]
    t=Table(len(q),BOOT+6)
    print('N prefixes n',len(q),'energy ratio to global, total a R O')
    for j,age in enumerate(LOCAL):
        for k,name in enumerate(d['arms']):
            print(age,name,np.round(q[:,j,k].mean(0),6))
            if name!='global':
                t.add(f'{age} {name} absolute ratio',q[:,j,k,0],upper=.8 if name=='entry' and age>=16384 else np.inf)
                t.add(f'{age} {name} proportion larger',q[:,j,k,0]>1)
        for k in (1,2):
            name=d['arms'][k]
            t.add(f'{age} {name} vs entry',q[:,j,k,0]-q[:,j,3,0],0 if age>=16384 else -np.inf)
            t.add(f'{age} {name} vs global',q[:,j,k,0]-1,upper=0 if age>=16384 else np.inf)
    t.report()


if __name__=='__main__' and sys.argv[1] in ('forecast','energy'):
    dict(forecast=forecast,energy=summary)[sys.argv[1]]()


def mixer(n,types):
    from train import Chain,setup,th
    setup()
    class Mixed(Chain):
        def __init__(self):
            self.sources=th.as_tensor(np.stack([MAPS[t] for t in types]).ravel(),device='cuda')
            super().__init__(n,('C',)*len(types))

        def gradients(self):
            q=self.halves()
            # Closest swaps leave the independent uniform coins free. No change to any RNG stream.
            bits=self.coin.index_select(1,self.sources).view(n,self.a,432)<.5
            g=th.where(bits,q[:,1::2],q[:,::2])
            return g,g
    return Mixed()


def audit():
    from train import init,resources,Chain,th,monotonic
    from check import oracle,reference
    tr=mixer(16,TYPES)
    initial=init(DEV+500,tr.n)
    seed=DEV+510
    tr.start(initial,0,seed)
    tr.advance(1)
    draws=tr.x.cpu().numpy()
    for i in range(tr.n):
        x=draws[i,0]
        mate0=reference(x,'C',tr.coin[i].cpu().numpy())
        np.testing.assert_array_equal(mate0,draws[i,4])
        g,h=[oracle(initial[i,0],z) for z in (x,mate0)]
        for j,mask in enumerate(MAPS.values()):
            a=np.where(tr.coin[i].cpu().numpy()[mask]<.5,h,g)
            np.testing.assert_allclose(a,tr.m[i,j].cpu().numpy()*10,atol=5e-7,rtol=5e-5)
            np.testing.assert_allclose(a*a,tr.v[i,j].cpu().numpy()*1000,atol=5e-7,rtol=5e-5)
    t=monotonic()
    out=tr.frames([512,4096,8192])
    print('mix dev 16 by 4 arms time',monotonic()-t)
    tr=mixer(16,TYPES[::-1])
    tr.start(initial,0,seed)
    alt=tr.frames([512,4096,8192])
    np.testing.assert_array_equal(out['state'],alt['state'][:,::-1])
    np.testing.assert_array_equal(out['w'],alt['w'][:,::-1])
    cmp=Chain(16,('C','D'))
    cmp.start(initial,0,seed)
    chk=cmp.frames([512,4096,8192])
    np.testing.assert_array_equal(out['x'],chk['x'])
    print('component m,v match stock FP64, order reversal and main anchor probes exact')
    resources()


def train(begin,end):
    from train import init,resources,monotonic
    tr=mixer(GROUP,TYPES)
    for g in range(begin,end,GROUP):
        d=load(file('main',g))
        tr.start(init(INIT+g,GROUP),0,TRAIN+g,panel(g))
        t=monotonic()
        out=tr.frames(STEPS,(512,8192,65536))
        np.testing.assert_array_equal(out['x'],d['x'][:,[TICKS.index(k) for k in STEPS]])
        print('mixed',g,'probes exact, finite',np.isfinite(out['w']).all(),'seconds',round(monotonic()-t,3))
        put(file('corr',g),arms=np.array(TYPES),steps=STEPS,**out)
    resources()


if __name__=='__main__' and sys.argv[1] in ('pilot','train'):
    dict(pilot=audit,train=train)[sys.argv[1]](*map(int,sys.argv[2:]))
