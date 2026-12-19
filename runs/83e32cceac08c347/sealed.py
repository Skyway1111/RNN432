"""The compact main forecast is independently reproducible from two 8192 profiles."""
from study import *
from hashlib import sha256


def check():
    with np.load(WORK/'frozen.npz') as p:
        for k,v in p.items():
            assert v.shape==(N,25,4,5) and np.isfinite(v).all()
            np.testing.assert_allclose(v.sum(-1),1.)
        q = p['winner']
        print('frozen',len(p.files),q.shape)
    with np.load(WORK/'risk.npz') as p:
        for k,v in p.items():
            assert v.shape==(N,25,12,5 if k=='wrong' else 28) and np.isfinite(v).all()
        print('failure forecasts',len(p.files))
    with np.load(HERE/'ref.npz') as z:
        x = z['b'][:,[5,3]]
        y = z['t'][:,[0,1,3,4]]
        mu,b = x.mean(0),y.mean(0)
    std = x.std((0,2))
    delta = np.moveaxis(x-mu,1,-1).reshape(-1,2)
    truth = np.moveaxis(y-b,1,-1).reshape(-1,4)
    beta = np.linalg.solve(delta.T@delta+.005*len(delta)*np.diag(std**2),delta.T@truth)
    h = concat(False,N,'land',['b'])['b'][:,:,[5,3]]
    v = np.maximum(b+np.einsum('...ij,ik->...kj',h-mu,beta),0.)
    v /= v.sum(-1,keepdims=True)
    print('unscaled slopes and max discrepancy',beta,np.max(abs(v-q)))
    np.testing.assert_allclose(v,q,rtol=0,atol=1e-12)
    for name in ('frozen','risk'):
        print(name,sha256((WORK/f'{name}.npz').read_bytes()).hexdigest())


if __name__=='__main__':
    check()
