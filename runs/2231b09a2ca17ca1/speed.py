"""Warm elapsed training per model-update. Same clock, optimizer, kernels and group size."""
from train import *

RULES=('N','D','half','A','B','C','F','L')


class Efficient(Chain):
    def __init__(self,n,name):
        self.name=name
        super().__init__(n,('D' if name=='half' else name,),raw=2)

    def inputs(self):
        if self.name=='N':
            self.x.normal_()
        else:
            self.x[:,0].copy_(th.randn(self.n,512,10,device='cuda'))
            if self.name in ('D','half'):return
            if self.name=='F':self.coin.uniform_()
            else:self.coin.zero_()
            self.mates(grid=(32,self.n,1),block=(256,1,1),
                       args=[self.x,self.coin,self.mode,self.k,2,self.mask])

    def gradients(self):
        if self.name!='half':return super().gradients()
        tmp=th.empty(self.n,1,32,27,16,device='cuda')
        self.backward(grid=(32,self.n,1),block=(256,1,1),
                      args=[self.x,self.w,self.leg,tmp,1,1,self.k])
        p=tmp.sum(2)
        g=th.cat((p[:,:,0],p[:,:,1:17].transpose(2,3).flatten(2),p[:,:,17:].flatten(2)),2)
        return g,g


def timing(steps,n=64,cycles=15):
    states=load(CACHE/'dev32_65536.npz')['snap'][:,0,2]
    assert n==64
    state=np.tile(states,(2,1,1))
    rng=np.random.default_rng(DEV+1809)
    tr=[Efficient(n,key) for key in RULES]
    for q in tr:
        q.start(state,4096,DEV+1880)
        q.advance(64)
    np.testing.assert_array_equal(tr[1].state(),tr[2].state())
    print('half and duplicate paths bitwise identical through 64 updates')
    vals=np.zeros((cycles,len(tr)))
    for k in range(cycles):
        for j in rng.permutation(len(tr)):
            q=tr[j]
            q.start(state,4096,DEV+1880+k)
            q.advance(32)
            begin=monotonic()
            q.advance(steps)
            vals[k,j]=1e6*(monotonic()-begin)/(steps*n)
    print('randomized interleaved wall us/model/update upload and warmup excluded',
          'loops',cycles,'steps',steps,'group',n)
    for j,name in enumerate(RULES):
        print(name,'quantiles',np.quantile(vals[:,j],[.1,.5,.9]).round(5),
              'ratio to N',np.quantile(vals[:,j]/vals[:,0],[.1,.5,.9]).round(5))
    print('raw random-bracket microseconds ordered',*RULES)
    print(np.round(vals,6))
    resources()


if __name__=='__main__':timing(384)
