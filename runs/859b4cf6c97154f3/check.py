"""Independent autograd with a separate final R and true projected labels."""
from time import process_time
import numpy as np
import torch
from scipy.special import ndtr
from model import RNG, P, matrices, init, advance, batches, prefix, candidates, gate

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def target(x, kind):
    # Average e_Y over the full permissible final-token interval for each example.
    b = len(x)
    ab = x[:,:9].argsort(dim=1,stable=True)[:,[-1,-2]]
    s,m = x[:,:9].gather(1,ab).flip(1).T
    v = x[:,9]
    y = torch.eye(10,dtype=x.dtype)[x.argsort(dim=1,stable=True)[:,-2]]
    if kind=="U":
        idx = v>=s
        y[idx]=0
        y[idx,ab[idx,0]]=torch.special.ndtr(-m[idx])/torch.special.ndtr(-s[idx])
    elif kind=="D":
        idx = v<m
        y[idx]=0
        y[idx,ab[idx,1]]=torch.special.ndtr(s[idx])/torch.special.ndtr(m[idx])
    else:
        return y
    y[idx,9]=1-y[idx].sum(1)
    return y


def stock(s,t,q,j,dtype=torch.float64):
    w=torch.tensor(s[0],dtype=dtype,requires_grad=True)
    a,r,o=matrices(w)
    rf=r.detach().clone().requires_grad_()
    x=torch.tensor(q.T,dtype=dtype)
    h=torch.zeros(len(x),16,dtype=dtype)
    for u in x[:,:-1].T:
        h=torch.relu(h@r.T+u[:,None]*a)
    z=torch.relu(h@rf.T+x[:,9,None]*a)@o.T
    p=torch.log_softmax(z,dim=1)
    ref={}
    for k in ["N","U","D"]:
        loss=-(target(x,k)*p).sum()/len(x)
        g,gr=torch.autograd.grad(loss,(w,rf),retain_graph=True)
        if k=="N":
            g[16:272]+=gr.ravel()
            normal=gr
            base=g
        ref[k]=base.clone()
        matrices(ref[k])[1][j]+=gr[j]-normal[j]
    opt=torch.optim.AdamW([w],lr=.01*min(t/16384,1)*max(.01,.01**(2*t/1048576)),weight_decay=.001)
    expected=[]
    for k in ["N","U","D"]:
        with torch.no_grad():
            w.copy_(torch.tensor(s[0]))
        opt.state[w]={"step":torch.tensor(float(t)),"exp_avg":torch.tensor(s[1],dtype=dtype),
                      "exp_avg_sq":torch.tensor(s[2],dtype=dtype)}
        w.grad=ref[k]
        opt.step()
        expected.append(torch.stack([ref[k],w.detach(),opt.state[w]["exp_avg"],opt.state[w]["exp_avg_sq"]]).numpy())
    return np.stack(expected)


def check_step(s,t,q,j):
    g=stock(s,t,q,j)
    active=[]
    for k in range(3):
        w=s.copy()
        r=advance(w,t,q[None],k,j,details=True)
        active.append(np.vstack([r[0,:P],w]))
    active=np.stack(active)
    dif=np.abs(g-active)
    print("step", t, j,"max abs g,W,m,v",dif.max((0,2)),"max grad",abs(g[:,0]).max())
    np.testing.assert_allclose(g[:,0],active[:,0],rtol=2e-4,atol=2e-5)
    np.testing.assert_allclose(g[:,1:],active[:,1:],rtol=2e-5,atol=2e-6)


def pilot():
    seed=2360000
    rng=RNG(2360010)
    check_step(init(seed),0,batches(rng,1)[0],0)
    panel=RNG(2360020).normal(size=(1024,10))
    timer=process_time()
    s=prefix(seed,2360030)
    print("prefix s",process_time()-timer)
    print("errors",candidates(s[0],panel))
    j=candidates(s[0],panel).argmin()
    q=batches(rng,1)[0]
    check_step(s,8192,q,j)
    check_step(s,8192,q,s[0,:16].argmin())
    print("gate", gate(s[0],panel,j))
    for mode in range(18):
        z=s.copy()
        q=batches(RNG(2360040),256)
        timer=process_time()
        tr=advance(z,8192,q,mode,j,details=False)
        elapsed=process_time()-timer
        print(mode,round(1e6*elapsed/256),gate(z[0],panel,j).round(6))


if __name__=="__main__":
    pilot()
