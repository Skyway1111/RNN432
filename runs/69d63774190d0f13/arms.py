"""Selective raw gradients. Match before constructing Adam moments and after taking the data step."""
from train import *

NAMES=('N','K','P','B','F','E','W','A','J','Z','Q','D','G','Pm','L','T','C','U','V')
MODE=dict(zip(NAMES,(0,1,2,3,4,5,6,7,8,9,1,0,1,2,11,12,13,14,15)))
SPECIAL=('N','full','zero','last','shift','other','lastM','shiftM','lastCE','shiftCE')
MODE.update(dict(zip(SPECIAL,(0,0,20,21,22,23,21,22,24,25))))
SPECIAL_TIME=(0,1,8,32,128,512)
CORE=('N','K','P','B','F','E','W','Q','D','G','Pm','L','T','C','U','V')
BLOCK=(16,256,160)

class Fork(Trainer):
    def setup(self):
        self.op=kernel('route.cu')
        self.code=gpu([MODE[k] for k in self.arms],th.int32)
        self.j=th.zeros(self.n,1,device='cuda',dtype=th.long)
        self.j32=th.zeros(self.n,device='cuda',dtype=th.int32)
        self.idx=th.zeros(self.n,1,device='cuda',dtype=th.long)
        self.col=gpu(np.arange(272,416,16)[None,:],th.long)
        self.trace=th.zeros(self.n,B,12,device='cuda')
        self.mm,self.path=th.zeros(2,self.n,9,device='cuda',dtype=th.double).unbind()
        self.means=th.zeros(self.n,12,device='cuda',dtype=th.double)
        self.meansq=th.zeros_like(self.means)
        self.base=th.zeros(self.n,2,device='cuda',dtype=th.double)
        self.round=th.zeros_like(self.base)
        self.special=self.arms==SPECIAL
        self.paired='G' in self.arms
        self.err=th.zeros(self.n,2,4,device='cuda')
        self.zeros=th.zeros_like(self.err)
        self.work=th.zeros(self.n,self.a,3,3,device='cuda',dtype=th.double)
        self.edit=th.zeros(self.n,1,device='cuda')
        self.multipliers=th.zeros(self.n,2,3,device='cuda')
        self.free=False
        if self.paired:
            self.first=self.arms.index('G')
            assert self.arms[self.first+1]=='Pm'

    def reset(self,state,age,key):
        super().reset(state,age,key)
        w,m,v=state.astype(float).transpose(1,0,2)
        j,_=address(w)
        self.j.copy_(gpu(j[:,None],th.long))
        self.j32.copy_(self.j[:,0])
        self.idx.copy_(self.j+416)
        self.mm.zero_()
        self.path.zero_()
        self.means.zero_()
        self.meansq.zero_()
        self.err.zero_()
        self.zeros.zero_()
        self.round.zero_()
        self.work.zero_()
        self.multipliers.zero_()
        self.mm[:,7:]=self.selected(self.m[:,0]).double()
        self.base.copy_(self.selected(self.w[:,0]).double())
        if self.special:
            _,_,o=split(w)
            c=o[:,:9].mean(1)-o[:,9]
            self.edit.copy_(gpu(.5*c[np.arange(len(j)),j,None]))
            self.project()

    def selected(self,z):
        return th.cat((z.gather(1,self.idx),z.gather(1,self.j)),1)

    def raw(self,x,w=None):
        return gradient(self.op,x,self.w if w is None else w,self.code,self.j32,self.trace)

    def norm(self,z):
        return th.stack([q.norm(dim=-1) for q in z.split(BLOCK,-1)],-1)

    def match(self,z,stage):
        i=self.first
        norm=self.norm(z)
        self.work[:,:,stage]+=norm.square()
        part=z[:,i:i+2]
        goal=norm[:,:1]
        old=norm[:,i:i+2]
        scale=goal/old.clamp_min(1e-30)
        for block,s in zip(part.split(BLOCK,-1),scale.unbind(-1)):
            block.mul_(s[...,None])
        actual=self.norm(part)
        miss=(old==0)&(goal>0)
        self.zeros[:,:,stage].add_(miss.sum(-1))
        err=((actual-goal).abs()/goal.clamp_min(1e-30)).masked_fill(miss,0)
        err=err.amax(-1)
        self.err[:,:,stage].copy_(th.maximum(self.err[:,:,stage],err))
        return z

    def gradients(self,x):
        if 'Q' in self.arms:
            self.q=self.arms.index('Q')
            # One extra ordinary copy at Q's own state supplies the uncensored moment input.
            extra=th.cat((self.w,self.w[:,self.q:self.q+1]),1)
            modes=th.cat((self.code,self.code[:1]))
            allg=gradient(self.op,x,extra,modes,self.j32,self.trace)
            g=allg[:,:-1]
            self.full=allg[:,-1].gather(1,self.idx)
        else:
            g=self.raw(x)
        if self.paired:
            self.match(g,0)
        return g

    def account(self,alpha,inv,decay):
        z=self.trace.mean(1).double()
        self.means.add_(z)
        self.meansq.add_(z.square())
        self.mm.mul_(.9)
        self.mm[:,:7].add_(z[:,:7],alpha=.1)
        def expand(p):
            return th.cat((p[:,:1].expand(-1,5),p[:,1:].expand(-1,2),p),1)
        v=self.selected(self.v[:,0]).sqrt()*inv+1e-8
        self.path.mul_(decay).add_(-alpha.double()*self.mm/expand(v).double())
        self.base.mul_(decay)

    def step(self):
        x=th.randn(self.n,B,10,device='cuda')
        g=self.gradients(x)
        decay,alpha,inv=self.rates.index_select(0,self.t)[0].unbind()
        self.m.lerp_(g,.1)
        if 'Q' in self.arms:
            g[:,self.q].scatter_(1,self.idx,self.full)
        self.v.mul_(.999).addcmul_(g,g,value=.001)
        den=self.v.sqrt()*inv+1e-8
        if 'D' in self.arms:
            d=self.arms.index('D')
            shifted=self.v[:,d].gather(1,self.j+self.col).mean(1,keepdim=True)
            den[:,d].scatter_(1,self.idx,shifted.sqrt()*inv+1e-8)
        step=alpha*self.m/den
        if not self.special:
            self.account(alpha,inv,decay)
        if self.paired:
            self.match(step,1)
            old=self.w*decay
        self.apply(decay,step)
        if self.paired:
            i=self.first
            sizes=self.norm(self.w-old)
            self.work[:,:,2]+=sizes.square()
            err=(sizes[:,i:i+2]-sizes[:,:1]).abs()/sizes[:,:1].clamp_min(1e-30)
            self.err[:,:,2].copy_(th.maximum(self.err[:,:,2],err.amax(-1)))
        if self.special:
            self.project()
        self.t.add_(1)
        return x

    def project(self):
        anchor=self.w[:,0].clone()
        x=self.idx
        anchor.scatter_add_(1,x,self.edit)
        self.w[:,1:].scatter_(2,x[:,None].expand(-1,self.a-1,-1),
                               anchor.gather(1,x)[:,None].expand(-1,self.a-1,-1))
        offset=self.w[:,1:]-anchor[:,None]
        lens=offset.norm(dim=-1)
        goal=lens[:,:1]
        part=offset[:,5:7]
        scale=goal/lens[:,5:7].clamp_min(1e-30)
        matched=th.where((lens[:,5:7]==0)[...,None],offset[:,:1],part*scale[...,None])
        self.w[:,6:8].copy_(matched+anchor[:,None])
        actual=(self.w[:,6:8]-anchor[:,None]).norm(dim=-1)
        err=(actual-goal).abs()
        self.err[:,:,0].copy_(th.maximum(self.err[:,:,0],err))
        self.zeros[:,:,0]+=((lens[:,5:7]==0)&(goal>0))

    def run(self,state,age,key,times=TIMES):
        self.reset(state,age,key)
        hist=[]
        last=0
        for k in times:
            if k>last:
                self.advance(k-last)
            assert self.t.item()==age+k
            hist.append(dict(w=self.w.clone(),m=self.selected(self.m[:,0]),v=self.selected(self.v[:,0]),
                             path=self.path.clone(),base=self.base.clone(),means=self.means.clone(),
                             sq=self.meansq.clone(),err=self.err.clone(),zeros=self.zeros.clone(),
                             work=self.work.clone(),probe=self.probe() if k else np.zeros((self.n,3,10),'f')))
            last=k
        def pack(t):
            values=[h[t] for h in hist]
            if t=='probe':
                return np.stack(values,1)
            return th.stack(values,1).cpu().numpy()
        return {k:pack(k) for k in hist[0]}

def launch(stage,age,rep,parts):
    dev=stage=='dev'
    names=(NAMES if rep==0 else CORE) if stage!='bad' else SPECIAL
    n=24 if dev else GROUP
    if dev:
        names=NAMES
    c=Fork(n,names)
    age_key=100 if age==131072 else 300
    for k in parts:
        tic=monotonic()
        state=read(('dev' if dev else 'base')+f'{k}_{age}')['s']
        key=DEV+350 if dev else START+1000+age_key+100*rep+k
        obs=c.run(state,age,key,SPECIAL_TIME if stage=='bad' else TIMES)
        save(f'{stage}{k}_{age}_{rep}',**obs)
        print('elapsed',monotonic()-tic,'nonfinite W counts',np.sum(~np.isfinite(obs['w'])))
    usage()

if __name__=='__main__':
    stage,age,rep,*parts=sys.argv[1:]
    assert stage in ('main','dev','bad')
    launch(stage,int(age),int(rep),list(map(int,parts)) or ([0] if stage=='dev' else range(N//GROUP)))
