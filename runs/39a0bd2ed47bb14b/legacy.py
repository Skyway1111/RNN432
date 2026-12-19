"""Same cuDNN batches and optimizer as 962048 IE. Only selected direct gradients are recomputed."""
from archive_cut import Legacy,vec
from train import *
from risk import site
from probe import strength,make,analyse

SEED = 962048
RUNS = 'NPRSCBUVAZ'


def legacy_state():
    with np.load(HERE/'calibration.npz') as z:
        return z['legacy'][1]


class Fork(Legacy):
    def __init__(self):
        self.edit = False
        self.norms = th.zeros(65536,device='cuda')
        self.error = th.zeros(2,device='cuda')
        self.choose = th.zeros(1,dtype=th.long,device='cuda')
        self.edges = th.arange(3,dtype=th.long,device='cuda')
        self.label = th.zeros(1,dtype=th.long,device='cuda')
        super().__init__()
        self.edit = True
        s = th.cuda.Stream()
        s.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(s):
            self.step()
        self.edited = th.cuda.CUDAGraph()
        with th.cuda.graph(self.edited,stream=s):
            self.step()
        th.cuda.current_stream().wait_stream(s)

    @th.no_grad()
    def gradients(self,x,h,logits,y):
        _,r,o = self.ps
        err = logits.softmax(1)
        err.scatter_add_(1,y[:,None],-th.ones_like(x[:,:1]))
        cur = (err@o)/1024
        units = []
        for t in range(9,0,-1):
            u = cur*(h[:,t]>0)
            units.append(u.index_select(1,self.edges))
            cur = u@r
        vals = th.stack(units[::-1],1)*h[:,:9].index_select(2,self.choose)
        a = x[:,:9]
        m = th.nn.functional.pad(a[:,:8],(1,0)).cummax(1).values
        rec = a>m
        small = rec&(th.erfc(a/2**.5)>=th.erfc(m/2**.5)/2)
        shuffled = rec.reshape(512,2,9).flip(1).reshape_as(rec)
        masks = th.stack([th.zeros_like(rec),rec,shuffled,~rec,th.ones_like(rec),small,rec&~small])
        removed = masks.index_select(0,self.label)[0]
        direct = (vals*(~removed[:,:,None])).sum((0,1))
        positions = 16*self.edges+self.choose
        self.delta = (vals.sum((0,1))-r.grad.flatten().gather(0,positions)).abs().max()
        r.grad.flatten().scatter_(0,positions,direct)

    def step(self):
        old = vec(self.ps)
        if not self.edit:
            super().step()
            dist = (vec(self.ps)-old).norm()[None]
            self.norms.scatter_(0,self.t-1,dist)
            return
        self.lr.copy_(self.rates.gather(0,self.t))
        self.opt.zero_grad(set_to_none=True)
        x = th.randn(1024,10,device='cuda')
        self.x2 = x
        target = x.argsort(1)[:,-2]
        h,last = self.net[0](x[...,None])
        logits = self.net[1](last[0])
        cross_entropy(logits,target).backward()
        self.grad0 = vec([p.grad for p in self.ps])
        self.gradients(x,h.detach(),logits.detach(),target)
        self.grad1 = vec([p.grad for p in self.ps])
        self.opt.step()
        delta = vec(self.ps)-old
        d = self.norms.gather(0,self.t)
        ratio = d/delta.norm().clamp_min(1.e-30)
        corr = delta*(ratio-1)
        for p,v in zip(self.ps,corr.split((16,256,160))):
            p.detach().add_(v.view_as(p))
        err = abs((vec(self.ps)-old).norm()-d)
        self.error.copy_(th.maximum(self.error,th.cat([err,self.delta[None]])))
        self.t.add_(1)

    def arm(self,state,ix,rng,t,arm):
        for k,col in enumerate(('weights','exp_avg','exp_avg_sq')):
            for p,q in zip(self.ps,th.from_numpy(state[k]).split((16,256,160))):
                target = p.detach() if k==0 else self.opt.state[p][col]
                target.copy_(q.view_as(target))
                self.opt.state[p]['step'].fill_(t)
        self.t.fill_(t)
        self.error.zero_()
        self.choose.fill_(int(ix[4 if arm=='U' else 0]))
        self.edges.copy_(th.as_tensor(ix[5:8] if arm=='V' else ix[1:4]))
        self.label.fill_(dict(P=0,R=1,U=1,V=1,S=2,C=3,B=4,A=5,Z=6)[arm])
        th.cuda.set_rng_state(rng)


def trial(t,limit,arms):
    state = legacy_state()
    k = [8192,16384,32768,65536].index(t)
    ix = site(state[k,0],state[max(0,k-1),0])[0]
    tr = Fork()
    tr.reset(SEED,SEED+2000000)
    src = tr.advance(t)
    np.testing.assert_array_equal(src,state[k])
    saved = th.cuda.get_rng_state()
    grid = sorted({t+1,t+limit,*range(t+4096,t+limit+1,4096)})
    rows,checks = [],[]
    initial = time.monotonic()
    for a in arms:
        if a!='N':
            tr.arm(src,ix,saved,t,a)
        prev,scope,probes = t,[],[]
        for step in grid:
            replay = tr.graph.replay if a=='N' else tr.edited.replay
            for _ in range(step-prev):
                replay()
            prev = step
            w = vec(tr.ps).cpu().numpy()
            scope.append(w)
            probes.append((tr.x if a=='N' else tr.x2)[::511].cpu().numpy())
            if step==t+1 and a!='N':
                old,new = tr.grad0.cpu().numpy(),tr.grad1.cpu().numpy()
                j = int(tr.choose.item())
                i = tr.edges.cpu().numpy()
                allowed = np.isin(np.arange(432),16+16*i+j)
                np.testing.assert_array_equal(old[~allowed],new[~allowed])
                if a in 'PRSCBAZ':
                    key = dict(P=0,R=0,S=1,C=2,B=0,A=6,Z=7)[a]
                    expected,extras = untied(tr.x2,th.tensor(src[0],device='cuda'),j,key)
                    ref = extras[0,i].cpu().numpy()
                    target = old[16+16*i+j] if a=='P' else np.zeros(3) if a=='B' else ref
                    np.testing.assert_allclose(new[16+16*i+j],target,atol=2.e-5,rtol=2.e-4)
        if a=='N':
            natural,post = np.stack(probes),th.cuda.get_rng_state()
            if t+limit==65536:
                np.testing.assert_array_equal(w,state[-1,0])
        else:
            np.testing.assert_array_equal(np.stack(probes),natural)
            assert th.equal(post,th.cuda.get_rng_state())
        assert tr.t.item()==grid[-1] and tr.lr.item()==RATES[prev-1]
        errs = tr.error.cpu().numpy().copy()
        if a=='N': errs[:] = 0
        assert errs[0]<1e-5 and np.isfinite(scope).all()
        rows.append(scope)
        checks.append(errs)
        print('IE',SEED,'cut',t,'sites',ix,a,'length discrepancy and gradient rounding',*errs,
              'sha',digest(w),'elapsed',round(time.monotonic()-initial,3))
    return dict(w=np.array(rows),sites=ix,errors=np.array(checks),probes=natural,steps=np.array(grid),arms=np.array(list(arms)))


def run_legacy(stage):
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(.35)
    print('legacy fork',th.__version__,th.cuda.get_device_name(),RUNS)
    if stage=='check':
        trial(32768,64,RUNS)
    else:
        t = int(stage)
        data = trial(t,65536-t,RUNS)
        print('full legacy trajectory exact, paired digests',digest(*data.values()))
        from pack import write
        write(f'ie{t}',data,True)
    resources()


def report(t):
    with np.load(HERE/f'ie{t}.npz') as z:
        w,sites,grid = z['w'],z['sites'],z['steps']
        print('legacy',SEED,'cut',t,sites,'all states',grid,'arms',RUNS,'max step discrepancy and full gradient reconstruction error',z['errors'].max(0))
    np.testing.assert_array_equal(w[0,-1],legacy_state()[-1,0])
    ps = [make(1710000+i,2048,8192) for i in range(2)]
    fields = 'A F q all same V nV Vauto otherV D erase L J Jauto six pair LL HL HH acc'.split()
    print('arm',*fields)
    for arm,rows in zip(RUNS,w):
        result = [{**strength(rows[-1],sites),**analyse(rows[-1],sites,p)[0]} for p in ps]
        print(arm,*(f'{np.mean([v[k] for v in result]):.6f}' for k in fields))
        print('A',*old(rows).round(3),'Q',*[round(strength(r,sites)['q'],3) for r in rows])


if __name__=='__main__':
    if sys.argv[1]=='report':
        report(int(sys.argv[2]))
    else:
        run_legacy(sys.argv[1])
