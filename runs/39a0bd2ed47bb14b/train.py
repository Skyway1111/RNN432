"""Same loss and recurrence on every arm. Only three tied gradient entries can change."""
import resource
from kernel import *

CUT = 8192
MID = 32768
END = 65536
ARMS = 'NRSCBUVDFMLGHAZW'
AFTER = 'NRSBCAZ'
MODES = dict(S=1,H=1,C=2,F=3,L=4,M=5,A=6,Z=7)


def make_init(start,n):
    w = np.stack([flat(initialize(i)) for i in range(start,start+n)]).astype('f')
    return np.stack((w,w*0,w*0),1)


def layout(arms,sites):
    # site specification [source, three receivers, alternate source, three alternate receivers]
    j = np.array([sites[:,4 if a=='U' else 0] for a in arms]).T.copy()
    i = np.stack([sites[:,5:8] if a=='V' else sites[:,1:4] for a in arms],1)
    mode = np.broadcast_to([MODES.get(a,0) for a in arms],j.shape)
    idx = np.stack((j,mode),-1).reshape(-1,2)
    assert ((j>=0)&(j<16)).all() and ((i>=0)&(i<16)).all()
    assert (np.diff(np.sort(i,axis=-1),axis=-1)>0).all()
    return idx,i.reshape(-1,3),(16+16*i+j[...,None]).reshape(-1,3)


class Trainer:
    def __init__(self,kernel,n,arms='N'):
        self.kernel,self.n,self.arms = kernel,n,arms
        self.b = b = n*len(arms)
        device = 'cuda'
        self.w = th.nn.Parameter(th.zeros(b,432,device=device))
        self.t = th.zeros(1,dtype=th.long,device=device)
        self.lr = th.zeros(1,device=device)
        self.rates = th.tensor(RATES,device=device)
        self.opt = th.optim.AdamW([self.w],lr=self.lr,weight_decay=.001,fused=True,capturable=True)
        self.idx = th.zeros((b,2),dtype=th.int32,device=device)
        self.i = th.zeros((b,3),dtype=th.long,device=device)
        self.ij = th.arange(3,device=device).expand(b,-1).clone()
        self.edit = len(arms)>1 and arms!=AFTER
        self.log = th.zeros((b,8),device=device,dtype=th.float64)
        def isarm(which):
            return th.tensor([a in which for a in arms]*n,device=device)[:,None]
        self.stock = isarm('N')
        self.norm = isarm(arms.replace('N','').replace('W',''))
        self.blank = isarm('B')
        self.energy = isarm('D')
        self.signed = isarm('GH')
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(3):
                self.step()
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph,stream=stream):
            self.step()

    def step(self):
        self.lr.copy_(self.rates.gather(0,self.t))
        self.x = th.randn(self.n,1024,10,device='cuda')
        p = self.w.detach()
        g,aux = backward(self.kernel,self.x,p,self.idx,len(self.arms))
        if self.edit:
            old = p.clone()
            orig = g.gather(1,self.ij)
            keep,total,energy = aux.gather(2,self.i[:,None].expand(-1,3,-1)).unbind(1)
            shrunken = orig*th.sqrt(energy/total.clamp_min(1e-30))
            same = th.where(keep==0,orig,orig.abs().copysign(keep))
            changed = th.where(self.blank,0.,th.where(self.energy,shrunken,th.where(self.signed,same,keep)))
            changed = th.where(self.stock,orig,changed)
            g.scatter_(1,self.ij,changed)
        self.w.grad = g
        self.opt.step()
        if self.edit:
            diff = p-old
            raw = diff.norm(dim=1,keepdim=True)
            target = raw.view(self.n,-1)[:,0:1].expand(-1,len(self.arms)).reshape(-1,1)
            ratio = th.where(self.norm,target/raw.clamp_min(1e-30),1.)
            p.add_(diff*(ratio-1))
            dist = (p-old).norm(dim=1,keepdim=True)
            err = th.where(self.norm,(dist-target).abs(),0.)
            stats = th.cat((dist,raw,(orig-changed).square().sum(1,True),orig.square().sum(1,True),
                            changed.square().sum(1,True),(orig*changed<0).float().sum(1,True)),1)
            self.log[:,:6].add_(stats)
            self.log[:,6:].copy_(th.maximum(self.log[:,6:],th.cat((err,err/target.clamp_min(1e-30)),1)))
        self.t.add_(1)

    def start(self,state,t,seed,sites=None):
        data = th.as_tensor(state,device='cuda')
        if data.ndim==3:
            data = data[:,None].expand(-1,len(self.arms),-1,-1)
        assert data.shape==(self.n,len(self.arms),3,432) and data.dtype==th.float32
        if sites is not None:
            for v,k in zip((self.idx,self.i,self.ij),layout(self.arms,sites)):
                v.copy_(th.as_tensor(k,device='cuda'))
        self.t.fill_(t)
        self.log.zero_()
        st = self.opt.state[self.w]
        st['step'].fill_(t)
        for buf,q in zip((self.w.detach(),st['exp_avg'],st['exp_avg_sq']),data.reshape(self.b,3,432).unbind(1)):
            buf.copy_(q)
        th.cuda.manual_seed(seed)

    def state(self):
        st = self.opt.state[self.w]
        assert st['step'].item()==self.t.item() and self.lr.item()==RATES[self.t.item()-1]
        x = th.stack([self.w.detach(),st['exp_avg'],st['exp_avg_sq']],1)
        return x.reshape(self.n,len(self.arms),3,432).cpu().numpy()

    def advance(self,steps):
        replay = self.graph.replay
        for _ in range(steps):
            replay()

    def frames(self,t0,grid):
        rows,inputs = [],[]
        for t in grid:
            assert t>t0
            self.advance(t-t0)
            rows.append(self.w.detach().clone())
            inputs.append(self.x[:,[0,511,1023]].clone())
            t0 = t
        logs = self.log.cpu().numpy().reshape(self.n,len(self.arms),8)
        assert np.isfinite(logs).all() and logs[:,:,6].max()<1e-5
        weights = th.stack(rows,1).reshape(self.n,len(self.arms),len(grid),432).cpu().numpy()
        states = self.state()
        assert np.isfinite(weights).all() and np.isfinite(states).all()
        return dict(w=weights,x=th.stack(inputs,1).cpu().numpy(),log=logs,state=states)


def verify_step(tr,src,t,sites):
    idx,rows,which = layout(tr.arms,sites)
    exp = np.repeat(src,len(tr.arms),0).astype(float)
    x,grads = tr.x,tr.w.grad
    worst = 0.
    for b in range(min(tr.n,2)):
        seen = {}
        srcw = th.from_numpy(src[b,0]).cuda()
        for col,arm in enumerate(tr.arms):
            z = b*len(tr.arms)+col
            j,mode = idx[z]
            if (j,mode) not in seen:
                seen[j,mode] = untied(x[b],srcw,j,mode)
            g,extra = seen[j,mode]
            truth = g.clone()
            if arm!='N':
                site = which[z]
                a,b2,c = extra[:,rows[z]]
                if arm=='B':
                    a = 0.
                if arm=='D':
                    a = g[site]*(c/b2.clamp_min(1e-30)).sqrt()
                if arm in 'GH':
                    a = th.where(a*g[site]<0,-g[site],g[site])
                truth[site] = a
            err = (truth-grads[z]).norm()/truth.norm().clamp_min(1e-10)
            worst = max(worst,err.item())
    assert worst<1e-4,worst
    g = grads.double().cpu().numpy()
    v,m,q = exp.transpose(1,0,2)
    m = .9*m+.1*g
    q = .999*q+.001*g*g
    raw = -RATES[t]*(.001*v+(m/(1-.9**(t+1)))/(np.sqrt(q/(1-.999**(t+1)))+1e-8))
    d = np.linalg.norm(raw,axis=1).reshape(tr.n,-1)
    d = (d[:,0:1]/d).reshape(-1)
    d[np.tile([a in 'NW' for a in tr.arms],tr.n)] = 1.
    target = np.stack((v+d[:,None]*raw,m,q),axis=1)
    obs = tr.state().reshape(-1,3,432)
    error = abs(target-obs).max((0,2))
    assert error[0]<1e-5,error
    print('first step relative vs untied, FP64 AdamW max abs errors',worst,error)


def verify(tr,base,sites):
    clock = CUT
    assert tr.arms==ARMS
    seed = PILOT+2000000
    tr.start(base,clock,seed,sites)
    tr.advance(1)
    verify_step(tr,base,clock,sites)
    g = tr.w.grad.view(tr.n,len(ARMS),432).cpu().numpy()
    # Compare every unselected coordinate exactly; validate complementary partitions.
    idx,rows,which = layout(ARMS,sites)
    for b in range(tr.n):
        for k,a in enumerate(ARMS):
            mask = np.ones(432,bool)
            mask[which[b*len(ARMS)+k]]=False
            np.testing.assert_array_equal(g[b,k,mask],g[b,0,mask])
    v = {a:g[:,i] for i,a in enumerate(ARMS)}
    for a in 'GH':
        np.testing.assert_array_equal(abs(v[a]),abs(v['N']))
    for l,r in [('RC','NB'),('AZ','NR'),('FML','NNR')]:
        err = abs(sum(v[x] for x in l)-sum(v[x] for x in r)).max()
        print('gradient partition',l,r,err)
        assert err<1e-5
    tr.advance(255)
    before = tr.state()
    raw = tr.log.cpu().numpy().reshape(tr.n,-1,8)
    print('256-step max absolute, relative equal-length error',raw[:,:,6:].max((0,1)))
    assert raw[:,:,6].max()<1e-5
    rec = tr.x.clone()
    tr.start(base,clock,seed,sites)
    tr.advance(256)
    np.testing.assert_array_equal(tr.state(),before)
    assert th.equal(rec,tr.x)
    print('Exact restart, gradients unchanged off three sites, signs preserve magnitude')
    return before[:,0].copy(),rec


def timing(tr,base,sites,steps):
    tr.start(base,CUT,PILOT+2000000,sites)
    th.cuda.synchronize()
    st = time.monotonic()
    out = tr.frames(CUT,[CUT+steps])
    elapsed = time.monotonic()-st
    print(tr.n,tr.arms,'us/update',round(elapsed*1e6/(tr.b*steps),4),
          'elapsed',round(elapsed,3),'equal norm abs,rel maxima',*out['log'][:,:,6:].max((0,1)))
    return elapsed


def pilot(kernel):
    sites = np.tile([15,0,6,3,1,2,4,5],(128,1))
    tr = Trainer(kernel,64)
    init = make_init(PILOT,64)
    tr.start(init,0,PILOT+1000000)
    tr.advance(CUT)
    base = tr.state()[:,0].copy()
    timing(tr,base,None,4096)
    for n in (4,8):
        br = Trainer(kernel,n,ARMS)
        s = sites[:n]
        stock,probe = verify(br,base[:n],s)
        norm = Trainer(kernel,n)
        norm.start(base[:n],CUT,PILOT+2000000)
        norm.advance(256)
        assert th.equal(norm.x,probe)
        np.testing.assert_array_equal(norm.state()[:,0],stock)
        print('Stock-only vs parallel stock and all inputs exactly equal',n)
        timing(br,base[:n],s,4096)


def cpu():
    precheck()
    sites = np.array([[5,2,3,7,1,8,4,6],[14,5,1,3,0,6,8,11]])
    idx,i,loc = layout(ARMS,sites)
    np.testing.assert_array_equal(idx[:,0],(loc[:,0]-16)%16)
    np.testing.assert_array_equal(i,(loc-16)//16)
    np.testing.assert_array_equal(idx[:,1],np.tile([0,0,1,2,0,0,0,0,3,5,4,0,1,6,7,0],2))
    assert layout('N',sites)[1].shape==(2,3)
    print('Mask layout and optimizer state precheck',make_init(PILOT,1).shape)


def resources():
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mem = th.cuda.max_memory_reserved()/2**20
    print('max RSS and CUDA MiB',rss,mem)
    assert rss<3400 and mem<8192


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='check':
        cpu()
    else:
        assert stage=='pilot'
        pilot(setup())
        resources()
