"""Do other weights halve the restoring force seen by the selected readout coefficient?"""
from clock import *
import sys

FRESH=5477520
PAST=('N','H10')
FULL=('N','H10','scalar','readout','hidden','a','R','receiver','rest','column',
      'scalar02','full02','adaptive','mean','rotate','sham')
PATH=(0,128,1024,8192)

def selected(w,j):
    a,_,o=split(w.astype(float))
    ix=np.arange(len(j)),j
    return a[ix]*(o[:,:9].mean(1)-o[:,9])[ix]

def free(j,arms):
    grid=np.arange(432)[None,:]
    unit=j[:,None]
    readout=grid>=272
    hidden=~readout
    incoming=(grid==unit)|((grid>=16)&(grid<272)&((grid-16)//16==unit))
    masks={'scalar':False,'scalar02':False,'readout':readout,'hidden':hidden,
           'a':grid<16,'R':hidden&(grid>=16),'receiver':incoming,
           'rest':hidden&~incoming,'column':readout & (grid%16==unit)}
    return np.stack([masks.get(name,True)|(grid==416+unit) for name in arms],1)

class Live(Trainer):
    def setup(self):
        super().setup()
        self.slot=kernel('slot.cu')
        self.mode=gpu([2 if k=='sham' else 1 for k in self.arms],th.int32)
        self.j=th.zeros(self.n,device='cuda',dtype=th.int32)
        self.index=th.zeros(self.n,self.a,1,device='cuda',dtype=th.long)
        self.dose=th.zeros(self.n,self.a,device='cuda')
        self.free=th.ones(self.n,self.a,432,device='cuda',dtype=th.bool)

    def gradients(self,x):
        g=super().gradients(x)
        d=source(self.slot,x,self.w,self.mode,self.j)[...,0]
        val=g.gather(2,self.index)[...,0]-self.dose*d
        return g.scatter_(2,self.index,val[...,None])

    def apply(self,decay,step):
        super().apply(decay,step)
        self.w.copy_(th.where(self.free,self.w,self.w[:,:1]))

    def run(self,s,j,dose,age,key):
        self.reset(s,age,key)
        self.j.copy_(gpu(j,th.int32))
        self.index.copy_(self.j[:,None,None].long()+416)
        self.dose.copy_(gpu(dose))
        self.free.copy_(gpu(free(j,self.arms),th.bool))
        out=[]
        last=0
        for t in PATH:
            self.advance(t-last)
            assert self.t.item()==age+t
            out.append(self.w.cpu().numpy())
            last=t
        w=np.stack(out,1)
        mask=~free(j,self.arms)
        assert not ((w-w[:,:,:1])*mask[:,None]).any()
        return w

def fit(s,j,age,key,c):
    c.reset(s,age,key)
    c.index.copy_(gpu(j,th.int32))
    c.idx[:,0].copy_(c.index.long()+416)
    c.advance(SPAN)
    state=c.state()[:,0]
    b=c.b.cpu().numpy()
    return state,b*state[np.arange(len(j)),0,j,None],c.probe()

def doses(gain,effect,high):
    u=np.divide(.1*gain,effect,out=np.full_like(gain,.1),where=effect>1).clip(0,.3)
    mean=u.copy()
    rot=u.copy()
    for tag in (high,~high):
        if tag.any():
            mean[tag]=u[tag].mean()
            rot[tag]=np.roll(u[tag],1)
    arr=np.full((len(u),len(FULL)),.1,'f')
    arr[:,0]=0
    arr[:,10:12]=.02
    arr[:,12:]=np.stack((u,mean,rot,u),1)
    return arr

def past(s,key,c,l):
    j,s0=address(s[:,0].astype(float))
    state,response,x=fit(s,j,T0,key,c)
    w=l.run(s,j,np.tile([0,.1],(len(s),1)),T0,key)
    np.testing.assert_array_equal(w[:,-1,0],state[:,0])
    score=selected(w[:,-1,0],j)
    applied=selected(w[:,-1,1],j)
    return dict(j=j,s0=s0,s=state,x=x,pastR=response,pastN=score,pastH=applied,d=score-s0,gap=score-applied)

def lock():
    native=Trainer(GROUP)
    c=Observe(GROUP)
    l=Live(GROUP,PAST)
    out=[]
    for k in range(N//GROUP):
        tic=monotonic()
        native.reset(initial(FRESH+k*GROUP,GROUP),0,5477720+k)
        native.advance(T0)
        out.append(past(native.state()[:,0],5477730+k,c,l))
        print('acquired coupled prior',k,monotonic()-tic)
    z={k:np.concatenate([r[k] for r in out]) for k in out[0]}
    z['dose']=doses(z['d'],z['gap'],z['s0']>=100)
    save('coupledLock',**z)
    usage()

def live(rep,ks):
    z=read('coupledLock')
    c=Observe(GROUP)
    l=Live(GROUP,FULL)
    for k in ks:
        sl=slice(k*GROUP,(k+1)*GROUP)
        s,j=z['s'][sl],z['j'][sl]
        key=5477740+10*rep+k
        tic=monotonic()
        native,resp,x=fit(s,j,AGE,key,c)
        w=l.run(s,j,z['dose'][sl],AGE,key)
        np.testing.assert_array_equal(w[:,-1,0],native[:,0])
        save(f'coupled{rep}_{k}',w=w,futureR=resp,probe=x)
        print('coupled fork',rep,k,monotonic()-tic,'nonfinite',np.sum(~np.isfinite(w)))
    usage()

def pilot():
    s=read('dev0_131072')['s'][:5]
    c=Observe(len(s))
    z=past(s,DEV+712,c,Live(len(s),PAST))
    d=doses(z['d'],z['gap'],z['s0']>=100)
    l=Live(len(s),FULL)
    state,response,_=fit(z['s'],z['j'],AGE,DEV+713,c)
    w=l.run(z['s'],z['j'],d,AGE,DEV+713)
    np.testing.assert_array_equal(state[:,0],w[:,-1,0])
    assert np.isfinite(w).all()
    print('pilot conditional derivative/full/restricted matched native and exact fixed coordinates',w.shape)
    usage()

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='pilot':pilot()
    elif mode=='lock':lock()
    elif mode=='live':live(int(args[0]),list(map(int,args[1:])) or range(N//GROUP))
    else:raise ValueError(mode)
