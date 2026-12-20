"""Selective live feedback relative to ordinary training. See feedback.txt."""
from train import *
from second import METHODS,EDITS,LABELS,TIMES,fit_one,join
from panel import panel

def idx(items):
    return th.tensor([LABELS.index(k) for k in items],device='cuda')

class Feedback(Chain):
    def __init__(self,n):
        super().__init__(n,len(LABELS))

    def setup(self):
        kernel()
        src = '#define FEEDBACK\n'+(HERE/'grad.cu').read_text()
        op = th.cuda._compile_kernel(src,'backward')
        code = {a:i for i,a in enumerate('FZIJXKBO')}
        codes = [code.get(k[0].upper(),0) for k in LABELS]
        self.mode = th.tensor([*codes,6,7],device='cuda',dtype=th.int32)
        self.mask = (self.mode[:-2]>=6)[None,:,None]
        self.source = (self.mode[:-2]==7).long()
        self.rescale = idx([m+a for m in 'boix' for a in EDITS])
        self.full = idx(['F'+a for _ in 'boix' for a in EDITS])
        self.onlyh = idx(['h'+a for a in EDITS])
        self.onlyr = idx(['r'+a for a in EDITS])
        self.anchor = th.zeros(self.n,self.a,432,device='cuda')
        self.diagnostics = th.zeros(self.n,len(self.full),3,device='cuda',dtype=th.double)
        return op

    def gradients(self,x):
        # Two extra evaluations supply the binary and old-choice gradients of N.
        rows = th.cat([self.w,self.w[:,:1],self.w[:,:1]],1)
        allg = gradient(self.op,x,rows,self.mode)
        base = allg[:,-2:].index_select(1,self.source)
        raw = allg[:,:-2]
        return th.where(self.mask,raw[:,:1]+(raw-base),raw)

    def project(self):
        super().project()
        fixed = self.w[:,:1]+self.anchor
        self.w[:,self.onlyh,272:] = fixed.index_select(1,self.onlyh)[:,:,272:]
        self.w[:,self.onlyr,:272] = fixed.index_select(1,self.onlyr)[:,:,:272]
        extra = self.w-fixed
        source = extra.index_select(1,self.full)
        data = extra.index_select(1,self.rescale)
        norm = lambda x:x.norm(dim=-1)
        goal,actual = norm(source),norm(data)
        # Re-anchor and normalize only free displacement, after the hard constraints.
        mul = goal/actual.clamp_min(1e-30)
        zero = (goal>0)&(actual==0)
        diff = th.where(zero[...,None],source,data*mul.unsqueeze(-1))
        base = fixed.index_select(1,self.rescale)
        self.w[:,self.rescale] = base+diff
        err = (norm(self.w.index_select(1,self.rescale)-base)-goal).abs()
        self.diagnostics[:,:,0].copy_(th.maximum(err,self.diagnostics[:,:,0]))
        self.diagnostics[:,:,1].add_(zero)
        self.diagnostics[:,:,2].add_(norm(diff-data))

    def reset(self,state,age,key,design):
        super().reset(state,age,key,design)
        self.anchor[:,:,272:].copy_(cuda(design['delta']))
        self.diagnostics.zero_()

    def run(self,s,age,key,design):
        obs = self.path(s,age,key,design,grid=TIMES)
        obs['diag'] = self.diagnostics.cpu().numpy()
        delta = design['delta'].astype('f')
        w = obs['w']
        assert np.isfinite(w).all()
        for a in EDITS:
            k = LABELS.index('Z'+a)
            np.testing.assert_array_equal(w[:,:,k,:272],w[:,:,0,:272])
            h,r = LABELS.index('h'+a),LABELS.index('r'+a)
            np.testing.assert_array_equal(w[:,:,r,:272],w[:,:,0,:272])
            np.testing.assert_array_equal(w[:,:,h,272:],w[:,:,0,272:]+delta[:,None,h])
        return obs

def refgrad(w,x):
    # Evaluate every masked loss in ordinary PyTorch with the actual hard labels.
    F = th.nn.functional
    theta = th.tensor(w,dtype=th.float64,requires_grad=True)
    data = x.double()
    y = x.sort(dim=1,stable=True).indices[:,-2]
    h = th.zeros(len(x),16,dtype=th.double)
    for v in data.T:
        h = (v[:,None]*theta[:16]+h@theta[16:272].view(16,16).T).relu()
    z = h@theta[272:].view(10,16).T
    ce = F.cross_entropy(z,y,reduction='none')
    last = (y==9)
    mid = last.double()
    binary = F.binary_cross_entropy_with_logits(z[:,9]-z[:,:9].logsumexp(1),mid,reduction='none')
    old = F.cross_entropy(z[:,:9],y,ignore_index=9,reduction='none')
    th.testing.assert_close(binary+old,ce,rtol=1e-12,atol=1e-12)
    tag = mid.roll(512)
    loss = (ce,ce*0,ce*mid,ce*(1-mid),ce*tag,ce*(1-tag),binary,old)
    return th.stack([th.autograd.grad(v.mean(),theta,retain_graph=True)[0] for v in loss]).numpy()

def audit():
    n = 4
    c = Feedback(n)
    for age in AGES[1:]:
        s = read(file('devstate',n,age))['s']
        ds = join([fit_one(v.astype(float),panel(DEV+300+i,NCAL,NCAL),panel(DEV+400+i,NDOSE))
                   for i,v in enumerate(s[:,0])])
        key = DEV+700+AGES.index(age)
        c.reset(s,age,key,ds)
        x = th.randn(n,1024,10,device='cuda')
        g = c.gradients(x).cpu().numpy()
        w = c.w.cpu().numpy()
        errors,relative = [],[]
        for i in range(n):
            base = refgrad(w[i,0],x[i].cpu())
            for a in EDITS:
                ref = refgrad(w[i,LABELS.index('F'+a)],x[i].cpu())
                for k,m in enumerate('FZIJXKBO'):
                    r = base[0]+(ref[k]-base[k])
                    miss = g[i,LABELS.index(m+a)]-r
                    errors.append(np.max(abs(miss)))
                    relative.append(np.linalg.norm(miss)/np.linalg.norm(r))
        print('CE masks and factorization',age,'n',len(errors),'abs',max(errors),'rel',max(relative))
        assert np.median(relative)<3e-6 and max(relative)<1e-3
        obs = c.run(s,age,key,ds)
        print('norm discrepancy, fallbacks',obs['diag'][...,0].max(),obs['diag'][...,1].sum())
        assert obs['diag'][...,0].max()<1e-5
        # Full paths in the modified kernel must match the original calculation.
        old = Chain(n,len(ARMS))
        old_ds = read(file('devdesign',n,age))
        ref = old.path(s,age,key,old_ds,TIMES)
        np.testing.assert_array_equal(ref['w'][:,:,:4],obs['w'][:,:,:4])
        np.testing.assert_array_equal(ref['x'],obs['x'])
        store(file('devfeedback',n,age),**obs)
        print('full kernel matched ordinary intervention trajectories exactly')

if __name__=='__main__':
    mode,*args = sys.argv[1:]
    if mode=='audit':
        audit()
    elif mode=='run':
        c = Feedback(GROUP)
        for arg in args:
            age,rep = map(int,arg.split('/'))
            for j in range(COUNT//GROUP):
                tic = monotonic()
                s = read(file('fresh',j,age))['s']
                ds = read(file('newfit',j,age))
                key = START+6400+j+rep*100+(0 if age==65536 else 20)
                obs = c.run(s,age,key,ds)
                store(file('feedback',j,age,rep),**obs)
                print('feedback group',age,rep,j,monotonic()-tic)
    else:
        raise ValueError(mode)
    resources()
