"""Forecast first, then count independent stratified reference hits."""
from project import *
from functools import lru_cache

DIRECTIONS=18
CONTEXTS=384
NHALF=64
METHODS=('rank','s4','s10','near10','near4','splitX','early','pair','collapsed','points','live')
MAIN=METHODS.index('pair')
NBOOT=20000

def cases(dev=False):
    for b in range(1 if dev else 6):
        for j in range(1 if dev else DIRECTIONS):
            z=rng(5450500 if dev else 5451000+b,j).standard_normal(432)
            c=contexts(rng(5450501 if dev else 5452000+b,j),64 if dev else CONTEXTS)
            for s,scale in enumerate(SCALES):
                yield b,j,s,read_model(b)+scale*z,c

def hard(w,c,cap,g):
    """Charge all proposed histories before calling the interruptible solver once."""
    count=(cap-4096)//45500
    assert count.min()>0 and count.max()<=4096
    ids=free_slots(c)
    shifts=g.random((len(c),7,6))
    a,r,o=w[:16],w[16:272].reshape(16,16).T.copy(),w[272:].reshape(10,16).T.copy()
    pred=np.empty((len(c),7,3))
    info=np.zeros((len(c),4))
    prob=masses(c)*7
    for h,(i,j,k,A,B,U) in enumerate(c):
        n=count[h]
        v=sobol(6)[:n,None,:]+shifts[None,h]
        v-=np.floor(v)
        xx=ndtri(np.maximum(1e-300,v*ndtr(U)))
        x=np.empty((n,7,10))
        layout=np.array([i,j,k],dtype=np.int32)
        x[:,:,layout]=[A,B,U]
        x[:,np.arange(7),ids[h]]=U
        lower=np.ones((7,10),dtype=bool)
        lower[:,layout]=False
        lower[np.arange(7),ids[h]]=False
        x[:,lower]=xx.reshape(n,-1)
        lines=np.tile(layout,(7*n,1))
        z=np.zeros((n,7,8))
        paid=4096+4550*n
        live_kernel()(7*n,9.,a,r,o,x,lines,int(cap[h]-paid),z,0)
        m=(z[:,:,3]>0).all(1).sum()
        used=paid+z[:,:,3].sum()
        assert used<=cap[h]
        info[h]=[cap[h] if m<n else used,paid,n,m]
        pred[h]=z[:m,:,:3].mean(0)/prob[h] if m else .5
    assert np.isfinite(pred).all() and pred.min()>=-1e-8 and pred.max()<=1+1e-7
    return pred,info

def prewarm():
    sobol(7)
    sobol(6)
    live_kernel()

def timing(w,c,gen):
    n=32
    sizes=np.full((len(c),3),n,np.int32)
    p=np.empty((len(c),7,3))
    x=inputs(c,sizes,gen)
    def packed(xx):
        LIB.simulate(ptr(w),len(c),ptr(c),ptr(xx),sizes.ctypes.data,ptr(p),None)
        return cond(p,c)
    def t(fn):
        start=time.perf_counter()
        fn()
        return (time.perf_counter()-start)/len(c)
    return np.median([[t(lambda:cond(estimate(w,c,*PRIMARY)[0],c)),t(lambda:packed(inputs(c,sizes,gen))),t(lambda:packed(x))] for _ in range(3)],0)

def forecast(b,j,s,w,c,dev=False):
    p=np.empty((len(METHODS),len(c),7,3))
    charged=np.zeros((len(METHODS),len(c)),np.int64)
    clocks=np.zeros(len(METHODS))
    key=5450502 if dev else 5454100+b
    for i,m in enumerate(METHODS):
        start=time.perf_counter()
        if m=='rank':
            p[i],_,work=solve(w,c,'rank')
            work[:,1]+=1024
        elif m=='s4': p[i],work=reuse(w,c)
        elif m=='pair':
            p[i],work,p[i+1],other,_=paired(w,c)
            charged[i+1]=other[:,:3].sum(1)
            split=work.copy()
        elif m=='collapsed': continue
        elif m=='points':
            p[i],charged[i]=point(w,c,charged[MAIN],rng(key,j,s,0))
        elif m=='live':
            p[i],live_stats=hard(w,c,charged[MAIN],rng(key,j,s,1))
            charged[i]=live_stats[:,0]
        else:
            args={'s10':(10,), 'near10':(10,1,'near'), 'near4':(4,1,'near'),
                  'splitX':(4,2,'near'), 'early':(4,1,'near',None,6)}[m]
            p[i],work=estimate(w,c,*args)
        clocks[i]=(time.perf_counter()-start)/len(c)
        if i<=MAIN: charged[i]=work[:,:3].sum(1)
    assert np.all(charged>0) and np.all(charged[-2:]<=charged[MAIN])
    assert np.all(np.isfinite(p)) and p.min()>=-1e-8 and p.max()<=1+1e-7
    clocks[MAIN+1]=np.nan
    return dict(w=w,c=c,p=p,mac=charged,main_cost=split,live=live_stats,clocks=clocks)

def reference(b,j,s,w,c,dev=False):
    counts=[]
    gate=[]
    for t in range(2):
        gen=rng(5450503 if dev else 5453000+b,j,s,t)
        blocks=[sample(w,block,NHALF,gen) for block in np.array_split(c,len(c)//32)]
        u,v=[np.concatenate(x) for x in zip(*blocks)]
        count=(u*NHALF).astype(np.uint16)
        np.testing.assert_array_equal(count/NHALF,u)
        counts.append(count)
        gate.append(v)
    return dict(count=np.stack(counts),active=np.stack(gate))

def smoke():
    prewarm()
    from audit import strict
    for b,j,s,w,c in cases(True):
        start=time.perf_counter()
        data=forecast(b,j,s,w,c,True)
        f=time.perf_counter()-start
        start=time.perf_counter()
        truth=reference(b,j,s,w,c,True)
        dt=time.perf_counter()-start
        p,x=estimate(w,c,*PRIMARY)
        np.testing.assert_equal(data['p'][MAIN],p)
        np.testing.assert_equal(data['main_cost'],x)
        q,_,_,_,_=paired(w,c,base=True)
        np.testing.assert_allclose(data['p'][1],q,atol=1e-9,rtol=0)
        _,y,z=strict(w,c,data['mac'][MAIN],rng(5450502,j,s,1))
        np.testing.assert_allclose(y,data['p'][-1],atol=1e-12,rtol=0)
        np.testing.assert_equal(data['mac'][-1],z[:,2])
        print('pilot',s,'seconds',f,dt,'linear projection', (f+dt)*DIRECTIONS*12*CONTEXTS/len(c))
        print('work',data['mac'].mean(1),'mean P',cond(p,c).mean(),'reference',cond(truth['count'].mean(0)/NHALF,c).mean())
        print('warm t per context for pair, fresh and packed 672 decisions',timing(w,c,rng(5450504,s)))
        print('sham delta',abs(p-data['p'][MAIN+1]).mean(),'strict live agreement',abs(y-data['p'][-1]).max())
        perm=rng(5450505,s).permutation(16)
        l=np.exp(rng(5450506,s).normal(size=16))
        v=np.r_[w[:16][perm]*l, (w[16:272].reshape(16,16)[perm][:,perm]*l[:,None]/l).ravel(),(w[272:].reshape(10,16)[:,perm]/l).ravel()]
        new=paired(v,c)
        for a,d in [(p,new[0]),(data['p'][MAIN+1],new[2])]:
            np.testing.assert_allclose(a,d,atol=1e-8,rtol=0)
            print('gauge and permutation error',abs(a-d).max())

def loc(tag,index):
    return TMP/f"{tag}-{index:03d}.npz"

def hash_data(h,d):
    for key,x in d.items():
        if key!='clocks': h.update(x.tobytes())

def phase(tag,begin=0,end=9999):
    if tag=='forecast': prewarm()
    start=time.perf_counter()
    h=hashlib.sha256()
    for i,row in enumerate(cases()):
        if not begin<=i<end: continue
        d=globals()[tag](*row)
        np.savez(loc(tag,i),**d)
        hash_data(h,d)
        if (i+1)%18==0: print(tag,i+1,'time',round(time.perf_counter()-start,2),'SHA256',h.hexdigest())

def replay():
    prewarm()
    for i,row in enumerate(cases()):
        b,j,s,w,c=row
        if j: continue
        f=forecast(*row)
        t=reference(*row)
        for name,d in [('forecast',f),('reference',t)]:
            with np.load(loc(name,i)) as z:
                for k,a in d.items():
                    if k!='clocks': np.testing.assert_array_equal(z[k],a)
        counts=np.full((4,3),NHALF,np.int32)
        p,g,x=sample(w,c[:4],counts,rng(5453000+b,j,s,0),return_x=True)
        p2,g2=independent(w,c[:4],counts,x)
        np.testing.assert_array_equal(t['count'][0,:4],p2*NHALF)
        np.testing.assert_allclose(t['active'][0,:4],g2,atol=1e-13,rtol=0)
        print('replay',NETS[b],s,'bitwise, independent choices',len(x),digest(f['p']))

if __name__=='__main__':
    phase(sys.argv[1],*map(int,sys.argv[2:])) if sys.argv[1] in ('forecast','reference') else globals()[sys.argv[1]]()
