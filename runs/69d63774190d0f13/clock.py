"""Observe one native training window, then fork with doses frozen in advance."""
from history import *

ARMS=('N','H10','H20','root','half','double','rotate','mean','shift','Iplus','both',
      'confident','E','close','won','D','match','sham')
MODES=(1,1,1,1,1,1,1,1,2,3,4,5,6,7,8,1,1,2)
GRID=(0,128,1024,8192,10240)

def source(slot,x,w,mode,index):
    n,a,_=w.shape
    out=th.empty(n,a,B,2,device='cuda')
    slot(grid=(64,n*a,1),block=(256,1,1),args=[x,w,out,a,mode,index])
    return out.mean(2)

class Observe(Trainer):
    def setup(self):
        super().setup()
        self.slot=kernel('slot.cu')
        self.index=th.zeros(self.n,dtype=th.int32,device='cuda')
        self.idx=th.zeros(self.n,1,device='cuda',dtype=th.long)
        self.mode=gpu([1]*self.a,th.int32)
        self.b,self.dm,self.dv,self.agg=th.zeros(4,self.n,2,device='cuda',dtype=th.double).unbind()

    def reset(self,state,age,key):
        super().reset(state,age,key)
        self.index.copy_(gpu(address(state[:,0].astype(float))[0],th.int32))
        self.idx[:,0].copy_(self.index.long()+416)
        for x in (self.b,self.dm,self.dv,self.agg):x.zero_()

    def step(self):
        x=th.randn(self.n,B,10,device='cuda')
        g=self.gradients(x)
        obs=source(self.slot,x,self.w,self.mode,self.index)[:,0].double()
        self.agg.add_(obs)
        raw=obs[:,:1]
        curv=obs[:,1:]
        dg=-raw+self.b*th.cat((curv,curv*0),1)
        def pick(z):
            return z[:,0].gather(1,self.idx).double()
        self.dm.mul_(.9).add_(dg,alpha=.1)
        self.dv.mul_(.999).addcmul_(dg,pick(g),value=.002)
        decay,alpha,inv=self.rates.index_select(0,self.t)[0].unbind()
        self.m.lerp_(g,.1)
        self.v.mul_(.999).addcmul_(g,g,value=.001)
        denom=self.v.sqrt()*inv+1e-8
        step=alpha*self.m/denom
        self.apply(decay,step)
        root=pick(self.v).sqrt().clamp_min(1e-24)
        den=root*inv+1e-8
        derivative=(self.dm-pick(self.m)*self.dv*inv/(2*root*den))/den
        self.b.mul_(decay).add_(-alpha*derivative)
        self.t.add_(1)
        return x

def forecast(c,state,key):
    c.reset(state,T0,key)
    c.advance(SPAN)
    assert c.t.item()==AGE
    s=c.state()[:,0]
    j,s0=address(state[:,0].astype(float))
    a,_,o=split(s[:,0].astype(float))
    idx=np.arange(len(s)),j
    a1=a[idx]
    slope=a1*(o[:,:9].mean(1)-o[:,9])[idx]
    response=c.b.cpu().numpy()*a1[:,None]
    return dict(s=s,j=j,s0=s0,slope=slope,response=response,d=slope-s0,agg=c.agg.cpu().numpy()/SPAN,
                x=c.probe())

def design(z):
    d=z['d']
    b=z['response'][:,0]
    high=z['s0']>=100
    u=np.divide(d,b,out=np.zeros_like(d),where=b>0).clip(0,.35)
    rot=u.copy()
    mean=u.copy()
    for tag in (high,~high):
        if tag.any():
            rot[tag]=np.roll(u[tag],1)
            mean[tag]=u[tag].mean()
    one=np.ones_like(u)
    values=[0,.1,.2,u,.5*u,2*u,rot,mean,u,-.1,.1,1,1,1,1,0,u,u]
    doses=np.stack([one*x for x in values],1).astype('f')
    return doses

def lock():
    c=Observe(GROUP)
    output=[]
    for k in range(CNT//GROUP):
        src=read(f'past{k}')['s']
        obs=forecast(c,src,NEW+400+k)
        output.append(obs)
    z={k:np.concatenate([r[k] for r in output]) for k in output[0]}
    doses=design(z)
    assert np.isfinite(doses).all()
    save('locked',**z,dose=doses)
    usage()

class Dose(Trainer):
    def setup(self):
        super().setup()
        self.slot=kernel('slot.cu')
        self.mode=gpu(MODES,th.int32)
        self.index=th.zeros(self.n,dtype=th.int32,device='cuda')
        self.idx=th.zeros(self.n,self.a,1,device='cuda',dtype=th.long)
        self.dose=th.zeros(self.n,self.a,device='cuda')
        self.mask=th.zeros(self.n,2,4,device='cuda')
        self.release=th.zeros(1,dtype=th.bool,device='cuda')
        self.col=gpu(np.arange(272,416,16)[None,:],th.long)
        self.err=th.zeros(self.n,2,2,device='cuda')

    def pre(self,state,j,dose,key):
        super().reset(state,AGE,key)
        self.index.copy_(gpu(j,th.int32))
        self.idx.copy_(self.index[:,None,None].long()+416)
        self.dose.copy_(gpu(dose))
        self.release.zero_()
        self.err.zero_()

    def match(self,y,stage):
        blocks=y.split((16,256,160),-1)
        nrm=lambda z:z.norm(dim=-1,keepdim=True)
        for part in blocks:
            sel=part[:,-2:]
            goal=nrm(part[:,:1])
            length=nrm(sel)
            scale=goal/length.clamp_min(1e-30)
            sel.mul_(th.where(self.release,1.,scale))
            err=((nrm(sel)-goal).abs()/goal.clamp_min(1e-30))[...,0]
            self.err[:,:,stage].copy_(th.maximum(self.err[:,:,stage],th.where(self.release,0.,err)))

    def step(self):
        x=th.randn(self.n,B,10,device='cuda')
        g=self.gradients(x)
        obs=source(self.slot,x,self.w,self.mode,self.index)
        adj=self.dose*obs[...,0]
        before=g.gather(2,self.idx)
        g.scatter_(2,self.idx,before-th.where(self.release,0.,adj)[...,None])
        self.match(g,0)
        decay,alpha,inv=self.rates.index_select(0,self.t)[0].unbind()
        self.m.lerp_(g,.1)
        self.v.mul_(.999).addcmul_(g,g,value=.001)
        den=self.v.sqrt()*inv+1e-8
        k=self.arms.index('D')
        target=self.idx[:,k]
        pooled=self.v[:,k].gather(1,self.index[:,None].long()+self.col).mean(1,keepdim=True)
        current=den[:,k].gather(1,target)
        den[:,k].scatter_(1,target,th.where(self.release,current,pooled.sqrt()*inv+1e-8))
        step=alpha*self.m/den
        self.match(step,1)
        self.apply(decay,step)
        self.t.add_(1)
        return x

    def run(self,state,j,dose,key):
        self.pre(state,j,dose,key)
        rows,xs=[],[]
        last=0
        for k in GRID:
            if last==SPAN:
                self.release.fill_(True)
            self.advance(k-last)
            assert self.t.item()==AGE+k
            rows.append(self.w.cpu().numpy())
            if k:xs.append(self.probe())
            last=k
        return dict(w=np.stack(rows,1),x=np.stack(xs,1),err=self.err.cpu().numpy())

def run(rep,parts):
    data=read('locked')
    c=Dose(GROUP,ARMS)
    for k in parts:
        sl=slice(k*GROUP,(k+1)*GROUP)
        tic=monotonic()
        obs=c.run(data['s'][sl],data['j'][sl],data['dose'][sl],NEW+500+10*rep+k)
        save(f'dose{rep}_{k}',**obs)
        print('live',rep,k,monotonic()-tic,'nonfinite',np.sum(~np.isfinite(obs['w'])))
    usage()

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='lock':
        lock()
    elif cmd=='run':
        run(int(args[0]),list(map(int,args[1:])) or range(CNT//GROUP))
    else:
        raise ValueError(cmd)
