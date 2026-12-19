"""Development-only numerical and timing gates."""
import torch as t
from train import *


def reference(w,x,d,penultimate=False):
    a,e,o,f = (t.tensor(p,dtype=t.double,requires_grad=True) for p in unpack(w,d))
    x = t.tensor(x,dtype=t.double)
    h = 0*x[:,0,None]*a
    for j,v in enumerate(x.T):
        r = f if j==x.shape[1]-1-int(penultimate) else e
        h = (a*v[:,None]+h@r.T).relu()
    y = x.argsort(dim=-1,stable=True)[:,-2]
    t.nn.functional.cross_entropy(h@o.T,y).backward()
    return np.concatenate([p.grad.numpy().ravel() for p in (a,e,o,f)])


def check(d):
    s = init(d,DEV,2)
    x = t.randn(2,B,NS[d],generator=t.Generator().manual_seed(DEV+3))
    x[:,0:8].fill_(1)
    z = t.tensor(s[:,0])[:,None].repeat(1,2,1)
    z[:,:,-d*d:] *= -.65
    cuts = t.tensor([[NS[d]-1,NS[d]-2]]*2,dtype=t.int32)
    g = gradient(kernel(d),x.cuda(),z.cuda(),cuts.cuda()).cpu().numpy()
    errs = []
    for k in range(2):
        for b in range(2):
            u = reference(z[k,b].numpy(),x[k].numpy(),d,b)
            errs.append(np.linalg.norm(g[k,b]-u)/np.linalg.norm(u))
    print('init gradient relative errors incl ties',d,errs)
    assert max(errs)<2e-5
