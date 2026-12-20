"""Unbroken alternatives to isolate gradient and optimizer arithmetic."""
from time import monotonic

from base import BASE, END, CUDA, CE, Stock, digest, flat, grouped, initial, np, rates, th, train
from panel import AGES, scramble


def reverse_panel(seeds, panel, stop):
    """Production group size and ordering check using only private development keys."""
    t0 = monotonic()
    other = np.arange(5556000,5556000+96-len(seeds))
    order = np.r_[other,seeds[::-1]]
    g = grouped(order)
    checked = []
    for t in AGES:
        if t>stop:
            break
        g.advance(t-g.age)
        state = g.state()
        expected = np.stack([panel[i][t][1] for i in seeds])
        actual = state[::-1][:len(seeds)]
        checked.append([t,np.max(np.abs(expected-actual)),int(np.array_equal(expected,actual))])
        if t:
            for j,i in enumerate(seeds,1):
                assert th.equal(g.x[-j],train.stock_x(i,t-1))
    print('simultaneous n=96 reversed development order, seed-age checks, exact, max err, seconds',
          len(seeds)*len(checked),sum(r[2] for r in checked), max(r[1] for r in checked),
          round(monotonic()-t0,2))
    return np.array(checked)


def siblings(seeds, panel, ps, stop):
    """Common grouped continuation. Match the same dose, or restrict it to W, m or v."""
    tic = monotonic()
    anchor = np.stack([panel[s][64] for s in seeds])
    s,g = anchor[:,0],anchor[:,1]
    p = np.stack([ps[i][64] for i in seeds])
    for j,seed in enumerate(seeds):
        assert np.array_equal(p[j],scramble(s[j],g[j],5553000+int(seed)%1000))
    starts = [s,g,p]
    for k in range(3):
        q = s.copy()
        q[:,k] = g[:,k]
        starts.append(q)
    n = len(seeds)
    tr = grouped(np.tile(seeds,len(starts)))
    tr.start(np.concatenate(starts,axis=0),t=64)
    tr.advance(stop-64)
    result = tr.state().reshape(len(starts),n,3,432)
    assert np.array_equal(result[1], np.stack([panel[i][stop][1] for i in seeds]))
    print('grouped siblings S G P W-only m-only v-only at 64, through',stop,digest(result),
          'seconds',round(monotonic()-tic,2))
    return result


def production_grad_stock_update(seeds, stop):
    """F. The production gradient, overwritten grouped update and stock scalar-LR optimizer."""
    tic = monotonic()
    g = grouped(seeds)
    w = th.nn.Parameter(g.w.detach().clone())
    opt = th.optim.AdamW([w],lr=.01,weight_decay=.001)
    lr = th.optim.lr_scheduler.LambdaLR(opt,lambda t:min(1,t/BASE)*max(.01,.01**(2*t/END)))
    records = {}
    for t in range(stop):
        g.graph.replay()
        w.grad = g.w.grad
        opt.step()
        lr.step()
        g.w.detach().copy_(w.detach())
        if t+1 in (1,2,64,256,stop):
            state = opt.state[w]
            assert state['step'].item()==lr.last_epoch==g.t.item()==t+1
            records[t+1] = th.stack([w.detach(),state['exp_avg'],state['exp_avg_sq']],1).cpu().numpy()
    print('F (grouped gradient, default AdamW) through',stop,digest(records[stop]),
          'seconds',round(monotonic()-tic,2))
    return records


class Replay:
    def capture(self):
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(3):
                self.step()
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph,stream=stream):
            self.step()
        self.done = th.cuda.Event(blocking=True)

    def run(self, stop):
        replay = self.graph.replay
        for t in range(0,stop,256):
            for _ in range(min(stop-t,256)):
                replay()
            self.done.record()
            self.done.synchronize()


class Equations(Replay):
    """E. Explicit FP32 unrolled bmm/autograd and FP64 Adam equations, stored FP32."""
    def __init__(self,seeds):
        self.keys = th.as_tensor(seeds,device=CUDA)
        self.t = th.zeros(1,dtype=th.int64,device=CUDA)
        self.n = n = len(seeds)
        self.w = th.nn.Parameter(th.zeros(n,432,device=CUDA))
        self.m = th.zeros_like(self.w)
        self.v = th.zeros_like(self.w)
        self.capture()
        self.t.zero_()
        self.w.detach().copy_(th.tensor(initial(seeds)[:,0],device=CUDA))
        self.m.zero_()
        self.v.zero_()

    def step(self):
        x = train.draw(self.keys,self.t)
        y = x.argsort(-1)[:,:,-2].contiguous()
        self.x = x
        w = self.w
        a,r,o = w[:,:16],w[:,16:272].view(-1,16,16),w[:,272:].view(-1,10,16)
        h = th.relu(x[:,:,:1]*a[:,None,:])
        for j in range(1,10):
            h = th.relu(th.bmm(h,r.transpose(1,2))+x[:,:,j:j+1]*a[:,None,:])
        z = th.bmm(h,o.transpose(1,2))
        loss = CE(z.reshape(-1,10),y.flatten(),reduction='sum')/1024
        grad = th.autograd.grad(loss,w)[0].double()
        with th.no_grad():
            t = self.t.double()
            rate = .01*(t/BASE).clamp_max(1)*(.01**(2*t/END)).clamp_min(.01)
            m = .9*self.m.double()+.1*grad
            v = .999*self.v.double()+.001*grad.square()
            update = m/(1-.9**(t+1))/((v/(1-.999**(t+1))).sqrt()+1.e-8)
            w.copy_((1-.001*rate)*w.double()-rate*update)
            self.m.copy_(m)
            self.v.copy_(v)
            self.t.add_(1)

    def read(self):
        return th.stack([self.w.detach(),self.m,self.v],1).cpu().numpy()


class Cudnn(Replay):
    """C. Production cuDNN/autograd with GPU foreach AdamW and device bias correction."""
    def __init__(self,seed):
        net = Stock(seed).net
        self.model = net
        self.params = list(net.parameters())
        self.key = th.tensor([int(seed)],device=CUDA)
        self.t = th.zeros(1,dtype=th.int64,device=CUDA)
        self.rates = th.tensor(rates(BASE),device=CUDA)
        self.lr = th.zeros((),device=CUDA)
        self.opt = th.optim.AdamW(self.params, lr=self.lr,weight_decay=.001,
                                  foreach=True,capturable=True)
        self.capture()

    def step(self):
        self.opt.zero_grad()
        self.lr.copy_(self.rates.gather(0,self.t).squeeze())
        x = train.draw(self.key,self.t)[0]
        self.x = x
        y = x.argsort(-1)[:,-2]
        CE(self.model(x),y).backward()
        self.grad = flat(p.grad for p in self.params)
        self.opt.step()
        self.t.add_(1)

    def reset(self,seed,w):
        self.t.zero_()
        self.key.fill_(int(seed))
        for p,q in zip(self.params,th.as_tensor(w,device=CUDA).split((16,256,160))):
            p.detach().copy_(q.view_as(p))
            for v in self.opt.state[p].values():
                v.zero_()

    def read(self):
        states = [self.opt.state[p] for p in self.params]
        assert all(st['step'].item()==self.t.item() for st in states)
        return th.stack([flat(self.params),flat(st['exp_avg'] for st in states),
                         flat(st['exp_avg_sq'] for st in states)]).cpu().numpy()


def independent(seeds,panel,stop):
    t0 = monotonic()
    e = Equations(seeds)
    e.run(1)
    for i,s in enumerate(seeds):
        assert th.equal(e.x[i],train.stock_x(int(s),0))
    first = e.read()
    e.run(stop-1)
    assert e.t.item()==stop
    for i,s in enumerate(seeds):
        assert th.equal(e.x[i],train.stock_x(int(s),stop-1))
    state = e.read()
    print('E (explicit FP32, direct double optimizer) through',stop,digest(state),
          'first max W m v',np.max(np.abs(first-np.stack([panel[i][1][0] for i in seeds])),axis=(0,2)),
          'seconds',round(monotonic()-t0,2))
    return state


def crossed(seeds,panel,stop):
    t0 = monotonic()
    c = Cudnn(seeds[0])
    out = []
    for i in seeds:
        c.reset(i,panel[i][0][0,0])
        c.run(1)
        assert th.equal(c.x,train.stock_x(int(i),0))
        assert np.array_equal(c.read(),panel[i][1][0]), i
        c.run(stop-1)
        assert th.equal(c.x,train.stock_x(int(i),stop-1))
        out.append(c.read())
    print('C (cuDNN gradient, GPU AdamW) through',stop,digest(out),
          'seconds',round(monotonic()-t0,2))
    return np.stack(out)
