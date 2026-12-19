"""Same numbers of independent signs and sizes of groups, shuffled membership."""
from correlation import *
from paired import display
from crossing import probe,KEYS
from assay import Panel,evaluate,ROLEKEYS

TWO=('row','column')


def groups(k):
    p=np.random.default_rng([2339998,k]).permutation(GROUPS)
    out=np.stack([MAPS[s][p] for s in TWO])
    for ix,name in zip(out,TWO):
        np.testing.assert_array_equal(np.bincount(ix),np.bincount(MAPS[name]))
    return out.ravel()


def mixed():
    from train import Chain,th
    class Shuffled(Chain):
        def __init__(self):
            self.indices=th.zeros((GROUP,864),dtype=th.long,device='cuda')
            super().__init__(GROUP,('C','C'))

        def membership(self,g):
            x=np.stack([groups(i) for i in range(g,g+GROUP)])
            self.indices.copy_(th.tensor(x,device='cuda'))
            return x.reshape(GROUP,2,-1)

        def gradients(self):
            q=self.halves()
            use=self.coin.gather(1,self.indices).view(GROUP,2,432)<.5
            g=th.where(use,q[:,1::2],q[:,::2])
            return g,g
    return Shuffled()


def pilot():
    from train import init,monotonic,resources
    from check import oracle
    w=init(DEV+500,GROUP)
    tr=mixed()
    ids=tr.membership(0)
    tr.start(w,0,DEV+1900)
    tr.advance(1)
    state=tr.state()
    x,c=tr.x.cpu().numpy(),tr.coin.cpu().numpy()
    err=[]
    for i in [0,9,32,63]:
        a,b=[oracle(w[i,0],y) for y in (x[i,0],mate(x[i,0],'C'))]
        z=np.where(c[i,ids[i]]<.5,b,a)
        err.append(np.max(abs(state[i,:,1]*10-z)))
        np.testing.assert_allclose(state[i,:,2]*1000,z*z,atol=5e-7,rtol=5e-5)
    assert max(err)<5.e-7
    now=monotonic()
    tr.advance(4096)
    print('shuffled CPU stock max error',max(err),'projected lock per group beyond startup',16*(monotonic()-now))
    resources()


def train(n):
    from train import init,monotonic,resources
    tr=mixed()
    for g in range(0,n,GROUP):
        x=load(file('corr',g))
        source=tr.membership(g)
        tr.start(init(INIT+g,GROUP),0,TRAIN+g)
        now=monotonic()
        out=tr.frames([512,65536])
        np.testing.assert_array_equal(out['x'],x['x'][:,[STEPS.index(512),STEPS.index(65536)]])
        assert np.isfinite(out['state']).all()
        print('shuffled',g,'exact anchor probes, seconds',monotonic()-now)
        put(file('shuffle',g),state=out['state'],mapping=source)
    resources()


def measure(n):
    q=[load(file('shuffle',g)) for g in range(0,n,GROUP)]
    state=np.concatenate([z['state'] for z in q])
    ids=np.concatenate([z['mapping'] for z in q])
    np.testing.assert_array_equal(ids.reshape(n,-1),np.stack([groups(i) for i in range(n)]))
    raw,clamp=[],[]
    for i,models in enumerate(state[:,:,0]):
        p=Panel([TEST+i,8],4096)
        v=np.stack([evaluate(unpack(w),p)[0] for w in models])
        rng=np.random.default_rng([TEST+i,9])
        x=rng.normal(size=(4096,10))
        x=x[x[:,:9].max(1)>0]
        rotation=rng.integers(1,10)
        gates=v[:,ROLEKEYS.index('gate')]
        clamp.append([probe(unpack(w),x,int(e),rotation) for w,e in zip(models,gates)])
        raw.append(v)
    o=state[:,:,1,272:].reshape(n,2,10,16).astype(float)
    common=np.sqrt((o.mean(2)**2).mean(2)/np.maximum((o**2).mean((2,3)),1.e-30))
    put(ROOT/'shuffle_obs.npz',metrics=np.array(raw),probe=np.array(clamp),common=common,
        w=state[:,:,0],mapping=ids,keys=ROLEKEYS,arms=TWO,probe_keys=KEYS)


def report():
    z=load(ROOT/'shuffle_obs.npz')
    orig=load(ROOT/'corr_obs.npz')
    energy=load(ROOT/'corr_energy.npz')['trace'][:,-1,:,0]
    n=len(z['common'])
    t=Table(n,BOOT+62)
    print('Same sign counts, permuted weights n',n)
    for j,key in enumerate(TWO):
        group_size=16 if not j else 27
        mix=(group_size-1)/431
        rho=energy/energy[:,[0]]
        i=TYPES.index(key)
        expectation=(1-mix)*rho[:,3]+mix
        print(key,'group size',group_size,'energy ratio at N, original and expected under permutation',
              rho[:,i].mean(),expectation.mean())
        t.add(key+' shuffled common m',z['common'][:,j],.02)
        for k in ['std','hit','positive','elastic','share','dominant']:
            if k in ('std','hit','positive'):
                a=z['metrics'][:,j,ROLEKEYS.index(k)]
                b=orig['metrics'][:n,:,-1,ROLEKEYS.index(k)]
            else:
                a=z['probe'][:,j,KEYS.index(k)]
                b=orig['probe'][:n,:,KEYS.index(k)]
            t.add(key+' shuffled−intact '+k,a-b[:,i],.1 if k=='std' and j==0 else -np.inf)
            t.add(key+' shuffled−entry '+k,a-b[:,3])
            if k=='std':
                display(key+' shuffled worse than intact vs entry',
                        abs(t.w@(a-b[:,3]))-abs(t.w@(b[:,i]-b[:,3])),upper=0 if j==0 else np.inf)
    t.report()


if __name__=='__main__':
    dict(pilot=pilot,train=train,score=measure,report=report)[sys.argv[1]](*map(int,sys.argv[2:]))
