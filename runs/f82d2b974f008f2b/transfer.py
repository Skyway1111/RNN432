"""Independent suffix and graded reciprocal routing from the same ordinary checkpoint."""
import sys
from train import *
from grade import raw
from score import panels,measure

# (amount of f sent to E, amount of e sent to F)
COEFS = dict(N=(1,1),U=(0,0),M=(0,0),H=(.5,.5),A=(1,0),B=(0,1),L=(0,0),
              a=(1,0),b=(0,1),h=(.5,.5))
for k in (1,2,3):
    COEFS[f'+{k}'] = (.5+k/8,.5-k/8)
    COEFS[f'-{k}'] = (.5-k/8,.5+k/8)
for q in (25,75,95,99):
    COEFS[f's{q}'] = (q/100,q/100)
ORDER = tuple(COEFS)


class Sweep(Chain):
    def __init__(self,d):
        self.mix = t.tensor(list(COEFS.values()),device='cuda').T.contiguous()
        self.scale = [t.tensor([s not in skip for s in ORDER],device='cuda') for skip in
                      (('N','U','L','a','b','h'),('N','U'))]
        self.deviation = t.zeros(2,device='cuda')
        super().__init__(d,ORDER)

    def normed(self,blocks,j):
        norm = t.stack([p.norm(dim=-1) for p in blocks],-1)
        ratio = norm[:,:1]/norm.clamp_min(1e-30)
        factor = t.where(self.scale[j][None,:,None],ratio,1.)
        out = [p*s[...,None] for p,s in zip(blocks,factor.unbind(-1))]
        lengths = t.stack([p.norm(dim=-1) for p in out],-1)
        eps = (lengths-lengths[:,:1]).abs()/lengths[:,:1].clamp_min(1e-30)
        error = (eps*self.scale[j][None,:,None]).amax()
        self.deviation[j].copy_(t.maximum(self.deviation[j],error))
        return t.cat(out,-1)

    def step(self):
        self.x = t.randn(self.g,B,self.n,device='cuda')
        a,e,o,f = self.split(gradient(self.op,self.x,self.w,self.cuts))
        x,y = self.mix
        g = self.normed((a,e+x[:,None]*f,o,f+y[:,None]*e),0)
        _,decay,alpha,inv = self.rates.index_select(0,self.t)[0].unbind()
        self.m.lerp_(g,.1)
        self.v.mul_(.999).addcmul_(g,g,value=.001)
        update = alpha*self.m/(self.v.sqrt()*inv+1e-8)
        self.w.mul_(decay).sub_(self.normed(self.split(update),1))
        self.t.add_(1)


def sweep(d,check=False):
    tr = Sweep(d)
    starts = data(HERE/f'{tag(d)}.npz')
    if check:
        tr.reset(starts['cut'][:GROUP,1],8192,source(d,0,2))
        out = tr.frames(8192,GRID[:3])
        common = [ARMS.index(s) for s in ORDER[:7]]
        ref = raw(d,0,'live',1)
        np.testing.assert_array_equal(out['w'][:,:,:7],ref['w'][:,:3,common])
        np.testing.assert_array_equal(out['x'],ref['x'][:,:3])
        print('Exact through +128 in 64 starts',ORDER[:7],tag(d))
        return
    tr.deviation.zero_()
    responses,probes = [],[]
    for i in range(0,COUNT,GROUP):
        start = monotonic()
        tr.reset(starts['cut'][i:i+GROUP,1],8192,source(d,i,4))
        out = tr.frames(8192,(4096,))
        responses.append(out['w'][:,0])
        probes.append(out['x'][:,0])
        print('Transfer',tag(d),i,round(monotonic()-start,3))
    err = tr.deviation.cpu().numpy()
    assert err.max()<2e-6,err
    w,x = np.concatenate(responses),np.concatenate(probes)
    assert not np.any((x==starts['x'][:,1,5]).all(-1))
    rows = []
    for i,v in enumerate(w):
        panel = panels(d,i,device='cuda')
        row,_ = measure(v,d,panel,None,'cuda')
        rows.append(row)
    save(HERE/f'grid{tag(d)}.npz',w=w,x=x,scores=t.stack(rows).cpu().numpy(),error=err)
    resources()


if __name__=='__main__':
    sweep(int(sys.argv[1]),'check' in sys.argv)
