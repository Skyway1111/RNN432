from common import *
from az import zoo,learner
import torch

def prepare(seeds):
    for k in seeds:
        np.save(cache/f'i{k}',learner.initial(k)[0])

def preflight():
    s=learner.initial(5607900)
    q=gen(5607901,10)
    a,b=q[:5],q[5:]
    mask=a[:,0] > b[:,0]
    x,y=exchange(a,b,mask)
    assert np.array_equal(exchange(x,y,mask)[0],a)
    assert np.array_equal(exchange(x,y,mask)[1],b)
    assert np.array_equal(x[:,0],np.minimum(a[:,0],b[:,0]))
    print('Exchange OK',mask.sum(),'of',mask.size)
    net=zoo.training(zoo.initialize(5607900))
    z=s.copy()
    train(z,0,x)
    learner.advance(s,0,x)
    assert np.array_equal(s,z)
    for step in x:
        u=torch.from_numpy(step.T.copy())
        zoo.update(net,u,u.argsort(dim=1,stable=True)[:,-2])
    print('Learner exact, stock 5-step W,m,v max deviations',abs(zoo.snapshot(net)-s).max(1))
    assert abs(zoo.snapshot(net)-s).max()<1e-6
    u=torch.from_numpy(y.transpose(0,2,1).reshape(-1,10)).double()
    model=zoo.initialize(5607900).double()
    torch.nn.utils.vector_to_parameters(torch.tensor(z[0],dtype=torch.float64),model.parameters())
    target = u.argsort(dim=1,stable=True)[:,-2]
    p=model[1](model[0](u[...,None])[1][0]).softmax(1).detach()
    q0,h=score(z,y)
    res=(1-p[np.arange(len(p)),target]).numpy()
    print('torch direct q peak',abs(q0.ravel()-res).max(),'hits',h,'vs',int((p.argmax(1)==target).sum()))
    assert (p.argmax(1)==target).sum()==h
    assert abs(q0.ravel()-res).max()<1e-6
    t=cpu()
    q=gen(5607902,1024)
    m=cpu()
    score(z,q)
    r=cpu()
    train(z,5,q)
    print('CPU 1024 gen/score/train',m-t,r-m,cpu()-r)
    print('versions',torch.__version__,np.__version__)
    prepare(range(5606000,5606032))
    prepare(range(5606200,5606216))

if __name__=='__main__':
    import sys
    if len(sys.argv)==1: preflight()
    else: prepare(range(int(sys.argv[1]),int(sys.argv[2])))
