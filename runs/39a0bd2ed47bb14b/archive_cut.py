"""Restore legacy Adam states. Require bitwise equality with published natural trajectories."""
from train import *


def vec(ps):
    return th.cat([p.detach().flatten() for p in ps])


class Legacy:
    def __init__(self):
        self.net = initialize(PILOT).cuda()
        self.ps = list(self.net.parameters())
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        self.lr = th.zeros(1,device='cuda')
        self.rates = th.tensor(RATES,device='cuda')
        self.opt = th.optim.AdamW(self.ps,lr=self.lr,weight_decay=.001,capturable=True,fused=True)
        s = th.cuda.Stream()
        s.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(s):
            for _ in range(3):
                self.step()
        th.cuda.current_stream().wait_stream(s)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph,stream=s):
            self.step()

    def step(self):
        self.lr.copy_(self.rates.gather(0,self.t))
        self.opt.zero_grad(set_to_none=True)
        x = th.randn(1024,10,device='cuda')
        y = x.argsort(1)[:,-2]
        _,h = self.net[0](x[...,None])
        cross_entropy(self.net[1](h[0]),y).backward()
        self.x = x
        self.opt.step()
        self.t.add_(1)

    def reset(self,i,key):
        self.net.load_state_dict(initialize(i).state_dict())
        self.t.zero_()
        for p in self.ps:
            for v in self.opt.state[p].values():
                v.zero_()
        th.cuda.manual_seed(key)

    def advance(self,n):
        f = self.graph.replay
        for _ in range(n):
            f()
        return th.stack([vec(self.ps),*(vec(self.opt.state[p][k] for p in self.ps)
                                      for k in ('exp_avg','exp_avg_sq'))]).cpu().numpy()


def original():
    with archive('memory') as z:
        ix = np.where(z['saved'][:,0]=='IE')[0]
        dates = z['saved'][ix,1].astype(int)
        rows = z['w'][:,ix]
        assert np.array_equal(dates[-4:],[8192,16384,32768,65536])
        return rows[:,-4:]


def recover(count):
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(.35)
    print('legacy',th.__version__,th.version.cuda,th.backends.cudnn.version(),th.cuda.get_device_name())
    dev = previous()
    tr = Legacy()
    rows = []
    for k in range(count):
        i = 813000+k
        tr.reset(i,i)
        start = time.monotonic()
        a = tr.advance(4096)
        b = tr.advance(4096)
        np.testing.assert_array_equal(np.stack([a[0],b[0]]),dev[k,:2])
        print('bitwise stock',i,digest(b),round(time.monotonic()-start,3))
        rows.append(b)
    if count==64:
        np.save(CACHE/'original.npy',np.stack(rows))
    if count in (1,64):
        data = original()
        for i in ([962048] if count==1 else [962004,962048,962054]):
            tr.reset(i,i+2000000)
            t0 = 0
            col = []
            for step,w in zip([8192,16384,32768,65536],data[i-962000]):
                b = tr.advance(step-t0)
                t0 = step
                np.testing.assert_array_equal(b[0],w)
                print('bitwise IE',i,step,digest(b))
                col.append(b)
            if count==64:
                np.save(CACHE/f'legacy{i}.npy',np.stack(col))
    resources()


if __name__=='__main__':
    recover(int(sys.argv[1]))
