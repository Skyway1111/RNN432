"""Change only the signed label force arriving at Rjj from its final occurrence."""
import sys
from time import monotonic
from spec import *

CROSS = ('N','U','rE','rL','sE','sL','sV','sR','sRand','sOwn')
TIMES = (2048,8192)
SPAN = (64,512,2048)
FRESH = FIRST+512


def sources(weights,j):
    D = []
    for w in weights:
        read = unpack(w)[2][:,j]
        D.append(read-read.mean())
    d = np.stack(D)
    old = d[:,:8]
    veto = -d[:,9,None]
    sd = d.std(1,keepdims=True).clip(min=1e-12)
    return np.vstack((old+veto,(old[0]/sd[0]+veto[1]/sd[1]),(old[1]/sd[1]+veto[0]/sd[0])))


def train(stage,first,n):
    import torch as th
    from train import Trainer,initial,setup,resources,gradient
    from acquire import record,BLOCK

    class Cross(Trainer):
        def __init__(self,kernel,n):
            self.reader = th.zeros(n,4,8,device='cuda')
            self.force = th.zeros(n,len(CROSS),9,dtype=th.float64,device='cuda')
            super().__init__(kernel,n,('N','U')+('N',)*(len(CROSS)-2))

        def reset(self,state,age,seed,pair,reader):
            self.start(state,age,seed,pair)
            self.reader.copy_(th.as_tensor(reader,device='cuda'))
            self.force.zero_()

        def step(self):
            self.lr.copy_(self.rates.gather(0,self.t))
            x = self.x = th.randn(self.n,1024,10,device='cuda')
            coin = (th.rand(self.n,2,device='cuda')[:,0]>=.5).float()*2-1
            w = self.w.detach()
            g,aux = gradient(self.kernel,x,w,self.ids,len(CROSS))
            basis = aux[:,2,:8].view(self.n,-1,8)
            direct = aux[:,1].gather(1,self.ids[:,0,None].long()).view(self.n,-1)
            live = direct[:,:1]
            raw = (basis[:,2:4]*self.reader[:,:2]).sum(2)
            sig = (basis[:,:1]*self.reader).sum(2)
            replacement = th.where(sig==0,live,live.abs().copysign(sig))
            r = th.cat((live,th.zeros_like(live),raw,replacement,
                        live.abs()*coin[:,None],live),1)
            delta = (direct-r).reshape(-1,1)
            g.scatter_(1,self.sites,g.gather(1,self.sites)-delta)
            self.w.grad = g
            self.opt.step()
            self.t.add_(1)
            d = delta.view(self.n,-1)
            zero = th.nn.functional.pad(((sig==0)&(live!=0)).float(),(4,2))
            self.force.add_(th.stack((r,r.abs(),r.square(),d,d.abs(),d.square(),
                                      (r*live<0).float(),zero,direct),2))
            self.parts = (basis,direct,r)

    original = setup()
    source = (HERE/'grad.cu').read_text()
    line = 'q[b][29][i]=H?da:0.f;'
    assert source.count(line)==1
    source = source.replace(line,'q[b][29][i]=at(h[9]>0?h[8]*alpha:0.f,j)*(A&&i==c);')
    kernel = th.cuda._compile_kernel(source,'gradient')
    n0 = 8 if stage=='pilot' else BLOCK
    standard = Trainer(original,n0)
    trial = Cross(kernel,n0)
    select_x = np.random.default_rng(TEST).normal(size=(2048,10))
    for i in range(first,first+n,n0):
        now = monotonic()
        dev = stage=='pilot'
        seed = DEV+301 if dev else FRESH+i
        standard.start(initial(seed,n0),0,DEV+2500 if dev else seed+2000)
        previous,t = [],0
        for age in TIMES:
            standard.advance(age-t)
            previous.append(standard.state()[:,0])
            t = age
        state = np.stack(previous,1)
        sites = np.array([select(w,select_x) for w in state[:,0,0]])
        reader = np.array([sources(pair[:,0],j) for pair,(j,_) in zip(state,sites)])
        weights,signals,probe = [],[],[]
        for u,age in enumerate(TIMES):
            seed2 = DEV+2600 if dev else seed+10000
            grid = np.array(SPAN)+age
            trial.reset(state[:,u],age,seed2,sites,reader)
            if dev:
                trial.advance(1)
                verify_step(trial,reader,state[:,u,0],sites,age)
                trial.reset(state[:,u],age,seed2,sites,reader)
            out = trial.run(grid)
            np.testing.assert_array_equal(out['state'][:,0],out['state'][:,-1])
            np.testing.assert_array_equal(out['w'][:,0],out['w'][:,-1])
            traces = trial.force.cpu().numpy()
            assert np.isfinite(traces).all()
            for col in range(4,10):
                np.testing.assert_array_equal(traces[:,col,1:3],traces[:,0,1:3])
            if dev:
                standard.start(state[:,u],age,seed2)
                ref = standard.run(grid)
                np.testing.assert_array_equal(ref['state'][:,0],out['state'][:,0])
                print('pilot literal N and reconstructed N exact; matched force and coin at',age)
            weights.append(out['w'])
            signals.append(traces)
            probe.append(out['x'])
        np.testing.assert_array_equal(*probe)
        kw = dict(w=np.stack(weights,1),force=np.stack(signals,1),base=state[:,:,0],sites=sites,x=probe[0])
        if dev:
            print('pilot',digest(*kw.values()))
        else:
            record('cross',i,kw,stage=='replay')
        print('paired block seconds',monotonic()-now)
    resources()


def basis(w,x,j):
    from scipy.special import ndtr
    order = x.argsort(1,kind='stable')
    high,y = order[:,[-1,-2]].T
    m = x[:,:8].argmax(1)
    z = x[np.arange(len(x)),m]
    p = ndtr(-x[:,9])
    q = ndtr(z)
    alpha = np.where(high==8,q/(p+q),np.where(y==8,0.,-p/(p+q)))
    alpha *= x[:,9]>z
    h = cond(w,x,True)
    return np.bincount(m,weights=h[:,8,j]*(h[:,9,j]>0)*alpha,minlength=8)/len(x)


def verify_step(tr,reader,weights,sites,age):
    from check import oracle
    signal,live,r = [tensor.cpu().numpy() for tensor in tr.parts]
    g = tr.w.grad.cpu().numpy().reshape(tr.n,-1,432)
    errs = []
    for i,(j,k) in enumerate(sites):
        x = tr.x[i].cpu().double().numpy()
        val = basis(weights[i],x,j)
        ref,_ = oracle(weights[i],x,j,k,('N','U'),[1.,1.])
        ix = 16+17*j
        d = ref[0,ix]-ref[1,ix]
        raw = reader[i]@val
        term = np.r_[d,0.,raw[:2],np.where(raw==0,d,np.copysign(abs(d),raw)),r[i,8],d]
        assert abs(abs(term[8])-abs(d))<1e-5
        all_g = np.broadcast_to(ref[1],g[i].shape).copy()
        all_g[:,ix]+=term
        errs.append([abs(signal[i]-val).max(),abs(d-live[i]).max(),
                     abs(r[i]-term).max(),np.max(np.linalg.norm(g[i]-all_g,axis=1)/np.linalg.norm(all_g,axis=1))])
    high = np.max(errs,0)
    print('direct basis, term, force, relative gradients vs FP64',age,high)
    assert high[:3].max()<1e-4 and high[-1]<.01


def pack(n=256):
    from blocks import cat
    z = cat('cross',n)
    idx = 16+17*z['sites'][:,0]
    z['beta'] = -np.take_along_axis(z['w'],idx[:,None,None,None,None],axis=4)[...,0]
    z['w'] = z['w'][:,:,:,1]
    print('age transfer archive',n,digest(*z.values()))
    np.savez_compressed(HERE/'cross.npz',**z)


def score(start,count):
    from score import Panel,evaluate
    z = np.load(HERE/'cross.npz')
    w,sites = z['w'][start:start+count],z['sites'][start:start+count]
    p = Panel()
    vals = np.stack([evaluate(w[:,q],sites,p,CROSS)[0] for q in range(2)],1)
    assert np.isfinite(vals).all()
    np.testing.assert_array_equal(vals[:,:,0],vals[:,:,-1])
    print('age transfer scores',start,count,digest(vals))
    np.save(CACHE/f'cross_scores{start}.npy',vals)


def summarize():
    from report import Draws,line,show
    from score import FID
    z = np.load(HERE/'cross.npz')
    vals = np.load(HERE/'cross_scores.npy')
    boot = Draws(len(vals))
    for k,age in enumerate(TIMES):
        beta = z['beta'][:,k]
        force = z['force'][:,k]
        obs = vals[:,k]
        np.testing.assert_array_equal(beta[:,:,1],obs[:,:,FID.index('beta')])
        print('Readout controls',age,'b at 64/512/2048 then H, S, both, openH, e, iid, force signed, abs, '
              'squared, total deviation vs natural signed, abs and squared, disagree sign, zero donor, live dA')
        b = beta.clip(-.5,1.5)
        for i,arm in enumerate(CROSS):
            print(arm,show(b[:,i].mean(0)),show(obs[:,i].mean(0)[[FID.index(a) for a in
                  ('accH','accS','joint','openH','e','acc')]]),show(force[:,i].mean(0)/2048))
        for j in range(4,len(CROSS)):
            np.testing.assert_array_equal(force[:,j,1:3],force[:,0,1:3])
        for l,r in [('sL','sE'),('rL','rE'),('sV','sR'),('sL','sRand'),('sE','sRand'),('N','U')]:
            a,d = CROSS.index(l),CROSS.index(r)
            for q,t in enumerate(SPAN):
                diff = b[:,a,q]-b[:,d,q]
                required = .0 if q==0 and (l,r) in (('sL','sE'),('rL','rE')) else None
                line(f'b {l}-{r} +{t}',diff.mean(),boot.means(diff),required,l=='rL')
            for field in ('accH','openH','accS','joint','acc','e'):
                diff = (obs[:,a]-obs[:,d])[:,FID.index(field)]
                sign = '-' if field=='openH' else '+'
                if sign=='-':
                    diff = -diff
                required = .01 if l=='sL' and r=='sE' and k==1 and field in ('accH','openH') else None
                line(f'{sign}{field} ({l}-{r}) +512',diff.mean(),boot.means(diff),required)
        d = b[:,6,0]-b[:,7,0]-.5*(b[:,5,0]-b[:,4,0])
        line('sV−sR minus half sL−sE +64',d.mean(),boot.means(d),0. if k==1 else None,True)


def main(stage,args):
    if stage in ('pilot','run','replay'):
        train(stage,*map(int,args))
    elif stage=='pack':
        pack()
    elif stage=='score':
        score(*map(int,args))
    elif stage=='gather':
        vals = np.concatenate([np.load(CACHE/f'cross_scores{i}.npy') for i in range(0,256,64)])
        assert len(vals)==256
        np.save(HERE/'cross_scores.npy',vals)
        print('readout choices',digest(vals))
    elif stage=='check':
        z = np.load(CACHE/'dev0000.npz')
        x = np.random.default_rng(DEV+323).normal(size=(1024,10))
        for w,(j,k) in zip(z['w'][:,0],z['sites']):
            reader = sources(w[[0,-1]],j)
            d = basis(w[0],x,j)
            np.testing.assert_allclose(reader[0]@d,d@(unpack(w[0])[2][:8,j]-unpack(w[0])[2][9,j]))
        print('basis and readout sign layout ok')
    else:
        assert stage=='report'
        summarize()


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
