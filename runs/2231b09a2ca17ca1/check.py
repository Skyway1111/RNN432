"""Independent development checks. Torch CPU sort/RNN/autograd, fresh draws per learner."""
import sys
from train import *

ARMS = ('N','U','D','A','B','C','H','F','L','R','CD','DC','CN','NC','D/C','N/C','BA','AB')


def reference(x,m,coin,mask=None):
    conditional = m
    if m in "PQXYGZI":
        m = dict(zip("PQXYGZI","CCAAFFC"))[m]
    if m=='D': return x.copy()
    y = th.tensor(x)
    val,ix = y.sort(dim=1,stable=True,descending=True)
    ties = (val[:,1:]==val[:,:-1]).any(1)
    left = 8 if m=='L' else 1
    ab = val[:,0]-val[:,1] <= val[:,1]-val[:,2]
    right = dict(A=0,B=2,C=(~ab)*2,H=ab*2,L=9,
                 R=(th.tensor(coin)>=.5)*2,F=(th.tensor(coin)*4).to(th.long)+6)[m]
    i = th.arange(len(y))
    k,l = ix[:,left],ix[i,right]
    out = y.clone()
    out[i,k],out[i,l]=y[i,l],y[i,k]
    if conditional in "PQXYGZI":
        group = th.tensor(colors(np.array(mask)))
        total = group[k]+group[l]
        coin = th.tensor(coin)
        heads = (coin*4)%1<.5
        use = (total>0)|((total==0)&heads)
        if conditional in "QYZ": use = ~use
        if conditional=="I": use=heads
        ties |= ~use
    out[ties]=y[ties]
    return out.numpy()


def oracle(w,x,fp64=True):
    net = zoo.initialize(DEV)
    dtype = th.float64 if fp64 else th.float32
    net.to(dtype)
    th.nn.utils.vector_to_parameters(th.tensor(w,dtype=dtype),net.parameters())
    x = th.as_tensor(x,dtype=dtype)
    labels = x.sort(dim=1,stable=True).indices[:,-2]
    h = net[0](x[...,None])[1][0]
    ce = th.nn.functional.cross_entropy(net[1](h),labels)
    return th.cat([g.flatten() for g in th.autograd.grad(ce,tuple(net.parameters()))]).numpy()


def pairs(ch):
    # Includes exact ties, simultaneous gap equality and swapped labels.
    ch.inputs()
    ch.x[0,0,:5] = th.arange(-2,3,device='cuda')[:,None]
    ch.x[0,0,5:8] = th.arange(10,device='cuda')
    ch.x[0,0,8:12,4] = ch.x[0,0,8:12,6]
    ch.mates(grid=(32,ch.n,1),block=(256,1,1),args=[ch.x,ch.coin,ch.mode,ch.k,ch.raw,ch.mask])
    arr = ch.x.cpu().numpy()
    coin = ch.coin.cpu().numpy()
    for i,X in enumerate(arr):
        for j,m in enumerate(ch.draws):
            if j>=ch.raw:
                q = reference(X[0],m,coin[i],ch.mask[i].item())
                np.testing.assert_array_equal(q,X[j])
                np.testing.assert_array_equal(reference(X[j],m,coin[i],ch.mask[i].item()),X[0])
    print('CUDA pair generation and inversion exact vs CPU stable sort',ch.draws)
    return arr


def stock(ch):
    arr=pairs(ch)
    for age in (0,1024,4096,16384,65536,END):
        w = np.stack([field.pack(zoo.checkpoint(i,age*1024)) for i in range(ch.n)]).astype('f')
        ch.w.copy_(th.tensor(w,device='cuda')[:,None])
        gm,gv = [x.cpu().numpy() for x in ch.gradients()]
        err=[]
        for i,X in enumerate(arr):
            refs = {}
            for arm,m,v in zip(ch.arms,gm[i],gv[i]):
                for name,z in zip(policy(arm)[:2],(m,v)):
                    if name not in refs:
                        x = np.concatenate([X[2 if name=='U' else 0],X[ch.draws.index(name)]])
                        refs[name] = z,[oracle(w[i],x,k) for k in (False,True)]
                    np.testing.assert_array_equal(z,refs[name][0])
                    err.append([np.linalg.norm(z-r)/np.linalg.norm(r) for r in refs[name][1]])
        print('relative gradient vs FP32/64 max',age,np.max(err,0))
        assert np.max(err)<.006


def adam(ch):
    s = init(DEV+100,ch.n)
    s[:,1:] = np.random.default_rng(DEV+181).uniform(1e-5,.001,s[:,1:].shape)
    for age in [0,1,512,8192,16383,16384,65536,524288,END-1]:
        ch.start(s,age,DEV+175+age%100)
        ch.advance(1)
        st = ch.state()
        ch.w.copy_(th.tensor(s[:,0,None],device='cuda'))
        g,h = (z.cpu().numpy().astype(float) for z in ch.gradients())
        w,m,v = s.astype(float).transpose(1,0,2)[:, :,None]
        m,v = .9*m+.1*g,.999*v+.001*h*h
        rate = float(rates()[age])
        p = (1-.001*rate)*w-rate*m/(1-.9**(age+1))/(np.sqrt(v/(1-.999**(age+1)))+1.e-8)
        for j,k in enumerate(ch.arms):
            d = policy(k)[-1]
            if d and age:
                diff = p-w
                p[:,j] = w[:,0]+diff[:,j]*(np.linalg.norm(diff[:,ch.arms.index(d)],axis=1)/
                                           np.linalg.norm(diff[:,j],axis=1))[:,None]
        err = abs(st-np.stack([p,m,v],2)).max((0,1,3))
        print('W m v vs CPU FP64 AdamW',age,err)
        assert err.max()<1.e-6


def path():
    arms = ('N','C','B','F','D','H')
    ch = Chain(1,arms)
    seed = DEV+44
    state = init(seed,1)
    ch.start(state,0,DEV+45)
    ref = [zoo.training(zoo.initialize(seed)) for a in arms]
    for i in range(128):
        ch.advance(1)
        raw = ch.x.cpu().numpy()[0]
        coin = ch.coin.cpu().numpy()[0]
        for arm,st in zip(arms,ref):
            z = raw[1] if arm=='N' else reference(raw[0],arm,coin)
            x = th.tensor(np.concatenate([raw[0],z]))
            zoo.update(st,x,x.sort(dim=1,stable=True).indices[:,-2])
        if i+1 in (1,2,8,32,64,128):
            diff = abs(ch.state()[0]-np.stack([zoo.snapshot(st) for st in ref]))
            print('unbroken vs stock CPU FP32 at',i+1,diff.max((0,2)))
            assert diff[:,0].max()<.001
    known = ch.state()
    solo = Chain(1,tuple(reversed(arms)))
    solo.start(state,0,DEV+45)
    solo.advance(128)
    np.testing.assert_array_equal(known,solo.state()[:,::-1])
    print('shuffled arms 128 updates bitwise',digest(known))


def marginal(ch):
    # Independent Gaussian rows, never count two siblings as independent.
    ch.start(init(DEV+200,ch.n),0,DEV+301)
    mask = ch.mask.cpu().numpy()
    count = 0
    y = []
    for _ in range(128):
        ch.advance(1)
        y.append(ch.x.cpu().numpy())
        coin = ch.coin.cpu().numpy()
        for j,mode in enumerate(ch.draws[ch.raw:],ch.raw):
            for i in range(ch.n):
                x = y[-1][i,0]
                np.testing.assert_array_equal(reference(x,mode,coin[i],mask[i]),y[-1][i,j])
        count += coin.size
    print('per-mate iid count',count)
    for mode,X in zip(ch.draws,np.stack(y).transpose(2,0,1,3,4)):
        x = X.reshape(-1,10).astype(float)
        p = np.bincount(x.argsort(axis=1)[:,-2],minlength=10)/count
        e = x.T@x/count-np.eye(10)
        print(mode,'max mean, cov-I, label-.1',abs(x.mean(0)).max(),abs(e).max(),abs(p-.1).max())
        assert max(abs(x.mean(0)).max(),abs(e).max()/1.5,abs(p-.1).max()/.3)<6/np.sqrt(count)


def pilot(n,horizon):
    tr = Chain(n,ARMS)
    x = init(DEV+500,n)
    tr.start(x,0,DEV+510)
    t = monotonic()
    out = tr.frames([a for a in [128,512,1024,2048,4096,8192,16384,32768,65536,131072] if a<=horizon],(512,1024,4096,8192,16384,65536))
    dt = monotonic()-t
    print('dev pilot',n,len(ARMS),horizon,'seconds',dt,'us/arm/update',1e6*dt/n/len(ARMS)/horizon)
    put(CACHE/f'dev{n}_{horizon}.npz',arms=np.array(ARMS),**out)
    print('end max abs W',abs(out['state'][:,:,0]).max((0,2)))
    tr = Chain(n,('C','D','N'))
    tr.start(x,0,DEV+510)
    tr.advance(horizon)
    np.testing.assert_array_equal(tr.state(),out['state'][:,[ARMS.index(k) for k in tr.arms]])
    print('3-arm replay exact',digest(tr.state()))


if __name__=='__main__':
    if sys.argv[1]=='gpu':
        ch = Chain(2,ARMS+tuple("PQXYGZI"))
        stock(ch)
        adam(ch)
        marginal(ch)
        path()
    elif sys.argv[1]=='pilot':
        pilot(*map(int,sys.argv[2:]))
    resources()
