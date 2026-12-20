"""Independent gradient, readout and gauge checks on known inputs."""
import numpy as np
from train import load, R, rng
import behavior
from probe import panel, traces, split

def independent(w,x):
    import torch
    from az import field, roles
    torch.set_num_threads(1)
    flat=torch.tensor(w,requires_grad=True)
    a=flat[:16]
    r=flat[R].reshape(16,16)
    o=flat[272:].reshape(10,16)
    h=torch.zeros((len(x),16),dtype=flat.dtype)
    pre=[]
    for col in torch.tensor(x).T:
        z=h@r.T+col[:,None]*a
        pre.append(z)
        h=torch.relu(z)
    y=torch.tensor(x).topk(2,dim=1).indices[:,1]
    logits=h@o.T
    loss=torch.nn.functional.cross_entropy(logits,y,reduction='sum')
    g=torch.autograd.grad(loss,[flat]+pre)
    hs,ds=traces(w,x)
    np.testing.assert_allclose(hs[-1],h.detach().numpy(),rtol=1.e-10,atol=1.e-10)
    np.testing.assert_allclose(ds,torch.stack(g[1:]).numpy(),rtol=1.e-9,atol=1.e-9)
    p=panel(w,x)
    np.testing.assert_allclose(p['grad'],g[0][R].numpy().reshape(16,16)/len(x),rtol=1.e-9,atol=1.e-9)
    win,ce,_=behavior.facts(w,x)
    np.testing.assert_array_equal(win,logits.argmax(1).detach().numpy())
    np.testing.assert_allclose(ce.sum(),loss.item(),rtol=1.e-9)
    assert roles.detector(field.unpack(w,16,10),x)==behavior.detector(w,x)
    s=np.exp(np.linspace(-1.,1.,16))
    uv=behavior.transfer(w,x)
    ref=behavior.transfer(behavior.gauge(w,s),x)
    err=[float(np.abs(a-b).max()) for a,b in zip(uv,ref)]
    assert max(err)<1.e-8
    print('stock autograd and detector match. gradient max abs',np.max(abs(p['grad']-g[0][R].numpy().reshape(16,16)/len(x))),'gauge raw/live/logits error',err)

if __name__=='__main__':
    independent(load(509)[-1,0].astype(float),rng(5677001).standard_normal((1024,10)))
