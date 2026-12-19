"""Before training, forecast early drift from the population gradient and the paired covariance.

Each block estimates mean CE descent using a common design independent of the intervention.
Only the covariance term uses the paired rows. There are no sampled batch updates here.
"""
import sys
from scipy.special import ndtri
from scipy.stats import qmc
from az import jumps
from train import *

METHODS = ('D','N','A','B','C','P','Q','sA','sB','sC','sP','sQ','lC','lP','lQ','oP','oQ','hP','hQ','rP','rQ')
STEPS = (128,256,512,768,1024)


@cache
def kernels():
    mates,_ = setup()
    return (mates,
            th.cuda._compile_kernel('#define PER_ROW\n'+(ROOT/'backward.cu').read_text(),'backward'),
            th.cuda._compile_kernel((ROOT/'batch.cu').read_text(),'batch'))


def design(seed,packs,horizon,block):
    nodes = []
    for i in range(horizon//block):
        v = qmc.Sobol(11,scramble=True,seed=int(seed+i)).random_base2(int(np.log2(256*packs)))
        z = np.concatenate((ndtri(v[:,:10]),v[:,10:]),1)
        nodes.append(np.concatenate((z,z*np.array([-1]*10+[1])),0))
    return np.array(nodes,dtype='f').reshape(-1,packs,512,11)


class Forecast:
    def __init__(self,n,seed,packs=2,block=8,methods=METHODS,steps=STEPS):
        self.methods,self.steps=methods,steps
        self.mates,self.rows,self.batch = kernels()
        self.n,self.packs,self.block = n,packs,block
        self.a = len(self.methods)
        self.draws = ['D','A','B','C','P','Q']
        self.k = len(self.draws)
        self.mode = asint([MODES.index(m) for m in self.draws])
        self.w = th.zeros(n,self.a,432,device='cuda')
        self.m,self.v = th.zeros_like(self.w),th.zeros_like(self.w)
        self.mask = asint(masks(DEV+781,n))
        self.design = th.tensor(design(seed,packs,self.steps[-1],block),device='cuda')
        self.x = th.empty(n*packs,self.k,512,10,device='cuda')
        self.t = th.zeros(1,dtype=th.long,device='cuda')
        legs,which = [],[]
        for i,m in enumerate(self.methods):
            q = m[-1]
            legs.extend([(0,i),(self.draws.index(q) if q in self.draws else 0,i)])
            which.append(0 if m.startswith('s') else 1 if m.startswith('l') or m=='N' else 2)
        self.legs = asint(legs)
        self.which = asint(which)[None,:,None]
        self.factors = th.ones_like(self.w)
        self.mixed = th.zeros_like(self.w,dtype=th.bool)
        for j,m in enumerate(self.methods):
            if m.startswith('o'): self.mixed[:,j,:272]=True
            if m.startswith('h'): self.mixed[:,j,272:]=True
        self.row_scale = th.tensor([m.startswith('r') for m in self.methods],device='cuda')[None,:,None]
        r = rates()[:self.steps[-1]].reshape(-1,block)
        t = np.arange(1,len(r)+1)*block
        q = np.column_stack((r.astype(float).sum(1),1/(1-.9**t),1/np.sqrt(1-.999**t)))
        self.schedule = th.tensor(q,dtype=th.float32,device='cuda')
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(2): self.update()
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph,stream=stream): self.update()

    def reset(self,w,mask):
        self.w.copy_(th.tensor(w,device='cuda')[:,None])
        self.mask.copy_(asint(mask))
        self.m.zero_()
        self.v.zero_()
        self.t.zero_()
        # If hidden states were fixed, a slot paired with probability p has this variance ratio.
        for i,m in enumerate(self.methods):
            if m in ('N','lC'):
                self.factors[:,i].fill_(1. if m=='N' else 8/9)
            if m in ('lP','lQ'):
                self.factors[:,i].fill_(2-5/9)
                p = .5+(1 if m=='lP' else -1)*colors(mask)*(2/9)
                values = np.repeat(2-10*p/9,16,axis=1).astype('f')
                self.factors[:,i,272:].copy_(th.tensor(values,device='cuda'))

    def gradients(self):
        z = self.design.index_select(0,self.t).expand(self.n,-1,-1,-1).reshape(-1,512,11)
        self.x[:,0].copy_(z[:,:,:10])
        coin = z[:,:,10].contiguous()
        mask = self.mask.repeat_interleave(self.packs)
        size = self.n*self.packs
        self.mates(grid=(32,size,1),block=(256,1,1),args=[self.x,coin,self.mode,self.k,1,mask])
        rows = th.empty(size,self.a,2,512,432,device='cuda')
        weights = self.w.repeat_interleave(self.packs,0)
        self.rows(grid=(32,size*self.a*2,1),block=(256,1,1),
                  args=[self.x,weights,self.legs,rows,self.a,2*self.a,self.k])
        stats = th.empty(self.n,self.a,3,432,device='cuda')
        self.batch(grid=(4,self.n*self.a,1),block=(128,1,1),args=[rows,stats,self.a,self.packs])
        return stats.unbind(2)

    def update(self):
        g,q,p = self.gradients()
        rho = p.sum(-1,keepdim=True)/q.sum(-1,keepdim=True).clamp_min(1.e-25)
        var = th.where(self.which==0,q*rho,th.where(self.which==1,q*self.factors,p))
        # Stronger scalar rival: each row gets its own exact trace multiplier.
        a,b = q.unflatten(-1,(27,16)),p.unflatten(-1,(27,16))
        scale = b.sum(-1,keepdim=True)/a.sum(-1,keepdim=True).clamp_min(1.e-25)
        var = th.where(self.row_scale,(a*scale).flatten(-2),var)
        var = th.where(self.mixed,2*q,var)
        self.m.lerp_(g,1-.9**self.block)
        self.v.lerp_(g.square()+var/1024,1-.999**self.block)
        lr,c1,c2 = self.schedule.index_select(0,self.t)[0].unbind()
        self.w.mul_(1.-lr*.001).sub_(lr*c1*self.m/(c2*self.v.sqrt()+1e-8))
        self.t.add_(1)

    def predict(self,w,mask):
        self.reset(w,mask)
        history=[]
        start=0
        for stop in self.steps:
            for _ in range((stop-start)//self.block): self.graph.replay()
            history.append(self.w.clone())
            start=stop
        assert self.t.item()*self.block==self.steps[-1]
        return th.stack(history,2).cpu().numpy()


def gradients(w,x):
    h,p = field.states(w,x)
    p[np.arange(len(x)),x.argsort()[:,-2]]-=1
    return jumps.rows(w,x,h,p,h[1:]>0)


def audit():
    tr = Forecast(2,DEV+1200)
    x = init(DEV+500,2)[:,0]
    mask=masks(DEV+787,2)
    tr.reset(x,mask)
    g,q,p = (a.cpu().numpy() for a in tr.gradients())
    X = tr.x.cpu().numpy().reshape(2,tr.packs,tr.k,512,10)
    diff = []
    for i,w in enumerate(x):
        w = unpack(w)
        base = gradients(w,X[i,:,0].reshape(-1,10).astype(float))
        for j,mode in enumerate(METHODS):
            k = tr.draws.index(mode[-1]) if mode[-1] in tr.draws else 0
            alt = gradients(w,X[i,:,k].reshape(-1,10).astype(float))
            true = base.mean(0),base.var(0),(base+alt).var(0)*.5
            diff.append([np.linalg.norm(a[i,j]-b)/np.linalg.norm(b) for a,b in zip((g,q,p),true)])
    print('mean, variance and paired variance rel err vs FP64 CPU',np.max(diff,0))
    assert np.max(diff)<5.e-5
    got = tr.predict(x,mask)
    np.testing.assert_array_equal(got,tr.predict(x,mask))
    print('bitwise forecast repeat',digest(got))
    resources()


def dev(packs,block,n,total):
    tr = Forecast(n,DEV+1200,packs,block)
    start=monotonic()
    out=[]
    assert total%n==0
    groups=masks(DEV+787,total)
    for i in range(0,total,n):
        out.append(tr.predict(init(DEV+500+i,n)[:,0],groups[i:i+n]))
    w = np.concatenate(out)
    print('dev predictions',packs,block,n,total,'elapsed',monotonic()-start)
    put(CACHE/f'pred{packs}_{block}.npz',w=w,mask=groups)
    resources()


if __name__=='__main__':
    if sys.argv[1]=='audit': audit()
    elif sys.argv[1]=='dev': dev(*map(int,sys.argv[2:]))


def acquire():
    from cohort import COUNT,GROUP,panel
    n = 8
    tr = Forecast(n,PROBE,packs=8,block=2)
    start = monotonic()
    rows = []
    ms = []
    for k in range(0,COUNT,GROUP):
        group=panel(k)
        ms.append(group)
        batch = []
        for i in range(0,GROUP,n):
            x = init(INIT+k+i,n)[:,0]
            out = tr.predict(x,group[i:i+n])
            if not np.isfinite(out).all():
                raise FloatingPointError(f'nonfinite forecast for starts {k+i}..{k+i+n-1}')
            batch.append(out)
        w = np.concatenate(batch)
        put(CACHE/f'pred{k}.npz',mask=group,w=w)
        rows.append(w[:,:,[2,4]])
        print('forecasted through',k+GROUP,'elapsed',round(monotonic()-start,2))
    put(ROOT/'birth.npz',mask=np.concatenate(ms),w=np.concatenate(rows),
        steps=np.array([512,1024]),methods=np.array(METHODS))
    resources()


if __name__=='__main__' and sys.argv[1]=='held':
    acquire()
