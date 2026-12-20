"""Readout and hidden transplants relative to N, on the *same* held examples."""
from time import monotonic
import sys
from score import Test,arr,forward,vet,METRICS
from spec import *
from train import resources

CROSS = ('N','D','T','M','d','t','eD','eT','pD','pT','pM')
CHECKS = (8,32,128,512)
WAYS = ('full','head','hidden','onset')

def cross(age,rep,j,pilot=False):
    tic = monotonic()
    n = 4 if pilot else GROUP
    path = file('dev',4,age) if pilot else file('live',j,age,rep)
    with np.load(path,allow_pickle=False) as f:
        w = arr(f['w'][:,[GRID.index(k) for k in CHECKS]][:,:,[ARMS.index(k) for k in CROSS]]).double()
        edit = arr(f['w'][:,0,[ARMS.index(k) for k in CROSS],272:]).double()
        edit = edit-edit[:,:1]
    with np.load(file('devdesign',4,age) if pilot else file('design',j,age)) as f:
        sigmas = f['stats'][:,0]
    if not pilot:
        ref = read(file('test',j,age,rep))['scores'][:,[GRID.index(k) for k in CHECKS]][:,:,[ARMS.index(k) for k in CROSS]]
    out = []
    for i in range(n):
        seed = DEV+600+i if pilot else START+4000+1000*rep+GROUP*j+i
        p = Test(seed)
        h = forward(w[i],p.x)
        o = w[i,:,:,272:]
        hn = h[:,:1].expand_as(h)
        on = o[:,:1].expand_as(o)
        # Each measure allocates a new score tensor. Class masking leaves h and o unchanged.
        variants = []
        for hh,oo in ((h,o),(hn,o),(h,on),(hn,on+edit[i])):
            a = p.measure(hh,oo,sigmas[i]).cpu().numpy()
            vet(a)
            variants.append(a)
        out.append(np.stack(variants))
    result = np.stack(out)
    if not pilot:
        for name in ('Y','acc','wrong'):
            m = METRICS.index(name)
            np.testing.assert_array_equal(result[:,0,:,:,m],ref[:,:,:,m])
        store(file('cross',j,age,rep),metrics=result)
    print('cross',age,rep,j,'s',monotonic()-tic)

if __name__=='__main__':
    if sys.argv[1]=='pilot':
        cross(65536,0,0,True)
    else:
        for arg in sys.argv[1:]:
            age,rep = map(int,arg.split('/'))
            for j in range(COUNT//GROUP):
                cross(age,rep,j)
    resources()
