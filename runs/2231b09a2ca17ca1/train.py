"""GPU training. One or more 512-row gradient evaluations per AdamW input.

CUDA geometry and graph capture adapted from pulse-growth 144c932.
Every fork of a learner sees the same first rows, iid partners and coupling coins.
"""
import resource
from functools import cache
from time import monotonic

import torch as th
from az import zoo
from spec import *

th.set_num_threads(1)
th.set_num_interop_threads(1)


def init(first,n):
    w = np.stack([zoo.flat(zoo.initialize(i)) for i in range(first,first+n)]).astype('f')
    return np.stack((w,w*0,w*0),1)


@cache
def setup():
    assert th.cuda.is_available()
    props = th.cuda.get_device_properties(0)
    th.cuda.set_per_process_memory_fraction(min(.6,5*2**30/props.total_memory))
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True
    th.cuda.manual_seed(DEV+999)
    print('PyTorch GPU',th.__version__,th.version.cuda,props.name,th.get_num_threads())
    return tuple(th.cuda._compile_kernel((ROOT/(name+'.cu')).read_text(),name)
                 for name in ('mates','backward'))


def resources():
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    mb = th.cuda.max_memory_reserved()/2**20
    print('peak RSS and CUDA reserved MiB',rss,mb)
    assert rss<3500 and mb<5500


def asint(a):
    return th.tensor(a,dtype=th.int32,device='cuda')


def policy(arm):
    """m source, v source, length donor. Two letters split m and v."""
    spec,_,target = arm.partition('/')
    if spec.endswith(('o','h')):
        assert spec[:2] in ('DP','DQ')
        spec = spec[:2]
    assert 1<=len(spec)<=2 and set(spec)<=set(MODES)
    return spec[0],spec[-1],target


class Chain:
    def __init__(self,n,arms=('N',),raw=4):
        assert len(set(arms))==len(arms) or all('/' not in k for k in arms)
        self.n,self.arms,self.a,self.raw = n,arms,len(arms),raw
        self.mates,self.backward = setup()
        rules = [policy(k) for k in arms]
        need = {k for m,v,_ in rules for k in [m,v]}
        assert raw in (2,4) and ('U' not in need or raw==4)
        self.draws = ['D','N','u','U'][:raw]+[m for m in MODES[2:] if m in need and m!='U']
        self.mask = asint(masks(DEV+431,n))
        self.mode = asint([MODES.index(m) if m in MODES else -1 for m in self.draws])
        self.k = len(self.draws)
        self.x = th.empty(n,self.k,512,10,device='cuda')
        self.coin = th.empty(n,512,device='cuda')
        self.legs, self.split, donors = [],[],[]
        for i,(m,v,d) in enumerate(rules):
            assert 'U' not in (m,v) or m==v
            def add(name):
                self.legs.append([self.draws.index(name),i])
                return len(self.legs)-1
            first = add('u' if m=='U' else 'D')
            second = add(m)
            third = second if m==v else first if v=='D' else add(v)
            self.split.append([first,second,third])
            if d:
                donors.append((i,arms.index(d)))
        self.leg = asint(self.legs)
        self.s = len(self.legs)
        self.src = th.tensor(self.split,device='cuda').T.contiguous()
        self.fork = any(m!=v for m,v,d in rules)
        self.mix = None
        if any(arm.endswith(('o','h')) for arm in arms):
            take = np.ones((1,self.a,432),bool)
            for j,arm in enumerate(arms):
                if arm.endswith('o'): take[:,j,:272]=False
                if arm.endswith('h'): take[:,j,272:]=False
            self.mix = th.tensor(take,device='cuda')
        self.donor = None
        if donors:
            assert all(rules[i][2]=='' for _,i in donors)
            self.donor = th.tensor(donors,device='cuda').T.contiguous()
        self.w = th.zeros(n,self.a,432,device='cuda')
        self.m,self.v = th.zeros_like(self.w),th.zeros_like(self.w)
        self.stats = th.zeros(n,self.a,4,dtype=th.double,device='cuda')
        t = np.arange(1,END+1)
        constants = np.column_stack((rates(),1/(1-.9**t),1/np.sqrt(1-.999**t))).astype('f')
        self.const = th.tensor(constants,device='cuda')
        self.t = th.zeros(1,dtype=th.long,device='cuda')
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

    def inputs(self):
        self.x[:,:self.raw].copy_(th.randn(self.n,self.raw,512,10,device='cuda'))
        self.coin.uniform_()
        if self.k>self.raw:
            self.mates(grid=(32,self.n,1),block=(256,1,1),
                       args=[self.x,self.coin,self.mode,self.k,self.raw,self.mask])

    def halves(self):
        tmp = th.empty(self.n,self.s,32,27,16,device='cuda')
        self.backward(grid=(32,self.n*self.s,1),block=(256,1,1),
                      args=[self.x,self.w,self.leg,tmp,self.a,self.s,self.k])
        p = tmp.sum(2)
        return th.cat((p[:,:,0],p[:,:,1:17].transpose(2,3).flatten(2),p[:,:,17:].flatten(2)),2)

    def gradients(self):
        g = self.halves()
        first = g.index_select(1,self.src[0])
        m = (first+g.index_select(1,self.src[1]))*.5
        v = (first+g.index_select(1,self.src[2]))*.5 if self.fork else m
        if self.mix is not None: v = th.where(self.mix,v,m)
        return m,v

    def step(self):
        self.inputs()
        gm,gv = self.gradients()
        lr,c1,c2 = self.const.index_select(0,self.t)[0].unbind()
        self.m.lerp_(gm,.1)
        self.v.mul_(.999).addcmul_(gv,gv,value=.001)
        new = self.w*(1.-.001*lr) - (lr*c1)*self.m/(c2*self.v.sqrt()+1e-8)
        if self.donor is not None:
            dest,src = self.donor.unbind()
            delta = new-self.w
            norm = delta.norm(dim=-1)
            mult = norm.index_select(1,src)/norm.index_select(1,dest).clamp_min(1e-25)
            new[:,dest] = self.w.index_select(1,dest)+mult[...,None]*delta.index_select(1,dest)
            power = (new-self.w).square().sum(-1)
            diff = (power.sqrt()-norm).abs()
            self.stats.add_(th.stack((power,power.sqrt(),norm,diff),2))
        self.w.copy_(new)
        self.t.add_(1)

    def start(self,state,age,seed,group=None):
        if group is not None:
            self.mask.copy_(asint(group))
        p = th.as_tensor(state,device='cuda')
        if p.ndim==3:
            p = p[:,None].expand(-1,self.a,-1,-1)
        assert p.shape==(self.n,self.a,3,432) and p.dtype==th.float32
        for target,value in zip((self.w,self.m,self.v),p.unbind(2)):
            target.copy_(value)
        self.t.fill_(age)
        self.stats.zero_()
        th.cuda.manual_seed(int(seed))

    def advance(self,count):
        replay = self.graph.replay
        for j in range(0,count,128):
            for _ in range(min(count-j,128)):
                replay()
            self.done.record()
            self.done.synchronize()

    def state(self):
        return th.stack((self.w,self.m,self.v),2).cpu().numpy()

    def frames(self,grid,moments=()):
        t = self.t.item()
        w,states,x,stats = [],[],[],[]
        for age in grid:
            assert t<age<=END
            self.advance(age-t)
            w.append(self.w.clone())
            x.append(self.x[:,[0,1,0],[0,511,1]].clone())
            if self.donor is not None: stats.append(self.stats.clone())
            if age in moments: states.append(th.stack((self.w,self.m,self.v),2))
            t = age
        assert self.t.item()==grid[-1]
        out = dict(w=th.stack(w,2).cpu().numpy(),x=th.stack(x,1).cpu().numpy(),
                   state=self.state())
        if states: out['snap'] = th.stack(states,2).cpu().numpy()
        if stats: out['stats'] = th.stack(stats,2).cpu().numpy()
        for name,v in out.items():
            if not np.isfinite(v).all():
                print('ALERT nonfinite',name,np.flatnonzero(~np.isfinite(v).reshape(self.n,-1).all(1)))
        return out
