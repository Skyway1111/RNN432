"""Check all three public archive sizes or one stored row per larger symbolic dimension."""
import numpy as np
from study import D
from estimate import estimate
from panel import ten,prefixes,four


def test():
    archive=np.loadtxt('results/experiments/tiny_sectors.txt',skiprows=1)
    with np.load('data/tiny.npz') as z:
        err=[]
        for b in range(5):
            for t in [0]+[2**s for s in range(20,31)]:
                w=tuple(z[f's{b}.{t}.{k}'] for k in ('Wi','Wh','Wo'))
                p=estimate(np.concatenate([a.ravel() for a in w]),2)
                truth=archive[(archive[:,0]==b)&(archive[:,1]==t),5].item()
                err.append(abs(p['probability']-truth))
        print('n2 compare 60 archived rounded sector integrals, max diff',max(err))
        assert max(err)<5.1e-10
    p=estimate(four(0,0),4)
    assert p['probability']==np.load(D/'p4.npy')[0,0,:,0].mean()
    print('n4',p)
    w=np.load(D/'extra5.npy')[0]
    p=estimate(w,5)
    assert p['probability']==np.load(D/'stable5.npy')[0,0]
    print('n5',p)
    p=estimate(ten(1),10,prefixes(1)[119])
    print('n10',p)
    assert abs(p['probability']-np.load(D/'p10.npy')[1,119,0])<1e-12

if __name__=='__main__':test()
