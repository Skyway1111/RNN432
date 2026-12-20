"""Cross the source of the gradient with the source of the logits on non-I examples."""
from arms import Fork,Trainer,gradient,kernel,gpu,usage
from spec import *
from clock import AGE,CNT,NEW
from functools import cache
from time import monotonic
import torch as th
import sys

NAMES=('N','full','I','shift','release','tiny','zero','liveErr','liveJ','binary','earlier',
       'onePct','tenPct','pulse','readout','hidden','R','Ionly','ninePct','noFeedback')
CODES=(0,0,21,22,21,21,21,32,31,0,21,21,21,21,21,21,21,24,21,20)
GRID=(0,1,8,32,128,512)
# Extra old-choice gradients at N, binary, earlier and full gradients for partial refresh arms.
EXTRAS=(0,9,10,11,12,13,14,15,16,18)

@cache
def compile_cross():
    kernel('route.cu')
    s=(HERE/'route.cu').read_text()
    def insert(before,code):
        nonlocal s
        assert s.count(before)==1
        s=s.replace(before,code+before)
    insert('extern "C" __global__',(HERE/'cross.cu').read_text()+'\n')
    insert('    const float *w=params+', '    if(mode==32 && !event(x,1)) source-=arm;\n')
    # A mode is constant across a full warp. Always run alternate for its two examples.
    insert('    float mx=i<9', '''    if(mode==31 || mode==32) {
        int target=(mode==31 ? m-arm : m);
        float alt=alternate(x,params+target*432,i);
        if(y!=9) z=alt;
    }
''')
    s=s.replace('old=(mode==13 && H)','old=(mode==30 || (mode==13 && H))')
    insert('    bool shamH=', '    if(mode==30 && y==9) dz=0;\n')
    return th.cuda._compile_kernel(s,'backward')

class Stress(Fork):
    def setup(self):
        self.op=compile_cross()
        self.j=th.zeros(self.n,1,device='cuda',dtype=th.long)
        self.j32=th.zeros(self.n,device='cuda',dtype=th.int32)
        self.idx=th.zeros(self.n,1,device='cuda',dtype=th.long)
        self.trace=th.zeros(self.n,B,12,device='cuda')
        self.code=gpu([*CODES,30,30,30,*([0]*7)],th.int32)
        self.copy=gpu(EXTRAS,th.long)
        self.frac=gpu([[0 if k in ('N','zero') else .0001 if k=='tiny' else .5 for k in NAMES]])
        self.anchor=th.zeros(self.n,self.a,device='cuda')
        self.delta=th.zeros_like(self.anchor)

    def reset(self,state,age,key,j=None):
        Trainer.reset(self,state,age,key)
        w=state[:,0].astype(float)
        if j is None:
            j=address(w)[0]
        self.j.copy_(gpu(j[:,None],th.long))
        self.j32.copy_(self.j[:,0])
        self.idx.copy_(self.j+416)
        _,_,o=split(w)
        c=(o[:,:9].mean(1)-o[:,9])[np.arange(len(w)),j]
        self.delta.copy_(gpu(c[:,None])*self.frac)
        self.project(True)

    def project(self,initial=False):
        m=self.w[:,0].gather(1,self.idx)
        self.anchor.copy_(m+self.delta)
        ix=self.idx[:,None].expand(-1,self.a,-1)
        if not initial:
            self.anchor[:,4]=self.w[:,4].gather(1,self.idx)[:,0]
        self.w.scatter_(2,ix,self.anchor[...,None])

    def gradients(self,x):
        w=th.cat((self.w,self.w.index_select(1,self.copy)),1)
        allg=gradient(self.op,x,w,self.code,self.j32,self.trace)
        g=allg[:,:self.a]
        old0,b,e,a1,a10,p,r,h,c,a9=allg[:,self.a:].unbind(1)
        # Binary-only refresh keeps the donor's old-choice CE; vice versa for earlier-only.
        g[:,9]+=old0-b
        g[:,10]+=e-old0
        g[:,11].lerp_(a1,.01)
        g[:,12].lerp_(a10,.1)
        g[:,13]=th.where((self.t-AGE)%10==9,p,g[:,13])
        g[:,14,272:]=r[:,272:]
        g[:,15,:272]=h[:,:272]
        g[:,16,16:272]=c[:,16:272]
        g[:,18].lerp_(a9,.09)
        return g

    def step(self):
        x=th.randn(self.n,B,10,device='cuda')
        g=self.gradients(x)
        decay,alpha,inv=self.rates.index_select(0,self.t)[0].unbind()
        self.m.lerp_(g,.1)
        self.v.mul_(.999).addcmul_(g,g,value=.001)
        step=alpha*self.m/(self.v.sqrt()*inv+1e-8)
        self.apply(decay,step)
        self.project()
        self.t.add_(1)
        return x

    def path0(self,state,j,key):
        self.reset(state,AGE,key,j)
        rows,offsets,err=[],[],[]
        last=0
        for k in GRID:
            self.advance(k-last)
            val=self.w.clone()
            rows.append(val.cpu().numpy())
            idx=self.idx[:,None].expand(-1,self.a,-1)
            diff=(val-val[:,:1])
            miss=diff.gather(2,idx)[...,0]-self.delta
            miss[:,4]=0
            err.append(miss.abs().max().item())
            diff.scatter_(2,idx,0.)
            offsets.append(th.stack([p.norm(dim=-1) for p in diff.split((16,256,160),-1)],-1).cpu().numpy())
            last=k
        w=np.stack(rows,1)
        np.testing.assert_array_equal(w[:,:,0],w[:,:,6])
        return dict(w=w,offsets=np.stack(offsets,1),err=np.array(err))

def run(rep):
    c=Stress(GROUP,NAMES)
    z=read('locked')
    for k in range(CNT//GROUP):
        sl=slice(k*GROUP,(k+1)*GROUP)
        t=monotonic()
        obs=c.path0(z['s'][sl],z['j'][sl],NEW+1400+10*rep+k)
        save(f'instability{rep}_{k}',**obs)
        print('stress',k,monotonic()-t,'nonfinite',np.sum(~np.isfinite(obs['w'])))
    usage()

if __name__=='__main__':
    run(int(sys.argv[1]))
