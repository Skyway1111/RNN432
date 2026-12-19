"""Same sharing coefficients, same number of updates per orientation, different block lengths."""
import sys
from transfer import Sweep,Chain,raw,panels,measure
from spec import *
from train import resources
import torch as t

BLOCKS = (1,8,32,128,512,2048)
NAMES = ('N','H','A','B')+tuple(f'{b}{s}' for b in BLOCKS for s in ('+','-'))


class Alternating(Sweep):
    def __init__(self):
        self.initial = t.tensor([(1.,1.),(.5,.5)]+[(1.,0.),(0.,1.)]*(1+len(BLOCKS)),device='cuda').T
        self.period = t.tensor([65536]*4+[b for b in BLOCKS for _ in range(2)],device='cuda')
        self.scale = [t.arange(len(NAMES),device='cuda')!=0]*2
        self.deviation = t.zeros(2,device='cuda')
        Chain.__init__(self,16,NAMES)

    def step(self):
        # 8192 is divisible by every paired period. A/B stay constant through the window.
        self.mix = t.where((self.t//self.period%2)==0,self.initial,self.initial.flip(0))
        super().step()


def run(check):
    tr = Alternating()
    starts = data(HERE/'16x10.npz')
    if check:
        tr.reset(starts['cut'][:GROUP,1],8192,source(16,0,2))
        out = tr.frames(8192,(1,8,32,128))
        ref = raw(16,0,'live',1)
        np.testing.assert_array_equal(out['w'][:,1:,:4],ref['w'][:,:3,[0,3,5,6]])
        for j,k in enumerate((1,8,32,128)):
            w = out['w'][:,j]
            for r,b in enumerate(BLOCKS):
                if b>=k:
                    np.testing.assert_array_equal(w[:,4+2*r:6+2*r],w[:,2:4])
                else:
                    assert not np.array_equal(w[:,4+2*r:6+2*r],w[:,2:4])
        print('Same until first switch, differing after, and 4 original controls bitwise')
        return
    weights = []
    grid = data(HERE/'grid16x10.npz')
    tr.deviation.zero_()
    for i in range(0,COUNT,GROUP):
        tr.reset(starts['cut'][i:i+GROUP,1],8192,source(16,i,4))
        out = tr.frames(8192,(4096,))
        z = out['w'][:,0]
        np.testing.assert_array_equal(z[:,:4],grid['w'][i:i+GROUP][:,[0,3,4,5]])
        np.testing.assert_array_equal(out['x'][:,0],grid['x'][i:i+GROUP])
        weights.append(z)
        print('Exact fixed controls',i)
    err = tr.deviation.cpu().numpy()
    assert err.max()<2e-6,err
    scores = []
    for i,v in enumerate(np.concatenate(weights)):
        row,_ = measure(v,16,panels(16,i,device='cuda'),None,'cuda')
        scores.append(row)
    y = t.stack(scores).cpu().numpy()
    np.testing.assert_allclose(y[:,:4],grid['scores'][:,[0,3,4,5]],rtol=1e-12,atol=1e-12)
    save(HERE/'lag.npz',scores=y,error=err,first16=weights[0][:16])
    resources()


if __name__=='__main__':
    run('check' in sys.argv)
