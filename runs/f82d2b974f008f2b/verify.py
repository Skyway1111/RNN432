"""Verify conditional forecasts with forward-mode AD, and selected redraw and control outcomes in NumPy."""
from replay import Learner,flatten
from recount import decision,sample,forecast
from spec import *
import torch as t
import sys


def ad(ordinary,other,x,y,which):
    a,e,o,f = ordinary.params
    de,df = [(other.params[k]-ordinary.params[k]).detach() for k in (1,3)]
    def forward(r,s):
        out = t.zeros(len(x),len(a))
        for k,v in enumerate(x.T):
            out = (out@(s if k==x.shape[1]-1 else r).T+v[:,None]*a).relu()
        return out@o.T
    def response(u,v):
        z,jvp = t.func.jvp(forward,(e,f),(u,v))
        if which=='Q':
            dp = (jvp-jvp.mean(1,keepdim=True))/z.shape[-1]
        else:
            _,dp = t.func.jvp(lambda z:z.softmax(1),(z,),(jvp,))
        return t.autograd.grad(z,(e,f),dp/len(x))
    if which=='block':
        be = response(de,t.zeros_like(df))[0]
        bf = response(t.zeros_like(de),df)[1]
    else:
        be,bf = response(de,df)
        if which=='Z':
            q = ((be*de+bf*df).sum()/(de.square()+df.square()).sum().clamp_min(1e-30))
            be,bf = q*de,q*df
    ga,ge,go,gf = other.gradient(x,y,ordinary.params)
    return [ga,ge+be,go,gf+bf]


def independent(state,batches,keys):
    native = Learner(state,16,'N',8192)
    others = [Learner(state,16,'V',8192) for _ in keys]
    for batch in batches:
        x = t.tensor(batch)
        y = x.argsort(dim=1,stable=True)[:,-2]
        g = native.gradient(x,y)
        gs = [ad(native,net,x,y,k) for net,k in zip(others,keys)]
        steps = native.step(g,g,None,None)
        for net,grad in zip(others,gs):
            net.step(grad,g,steps,native.params)
    return np.stack([flatten(net.params).numpy() for net in others])


def pack():
    start = data(CACHE/'16x10_0_pred_1.npz')['w'][:2,0,1:4]
    block = data(CACHE/'alt_0.npz')['w'][:2,0,2:3]
    live = np.concatenate([data(CACHE/f'16x10_{i}_live_1.npz')['w'][:,1] for i in range(0,COUNT,GROUP)])
    c = live[:,ARMS.index('E')].copy()
    c[:,-256:] = live[:,ARMS.index('F'),-256:]
    save(HERE/'audit.npz',check=np.concatenate((start,block),axis=1),c=c)


def audit(n):
    checks = data(HERE/'audit.npz')
    first = data(HERE/'16x10.npz')
    x = data(HERE/'fixed16x10.npz')['batches']
    keys = ('P','Q','Z','block')
    errors = []
    for i in range(2):
        z = independent(first['cut'][i,1],x[:,i],keys)
        errors.append(abs(z-checks['check'][i]).max(1))
    peak = np.max(errors,0)
    print('Independent torch.func.jvp and AdamW +8 weight error by forecast',keys,peak)
    assert peak.max()<.005
    extra = data(HERE/'extra.npz')
    grid = data(HERE/'grid16x10.npz')
    lag = data(HERE/'lag.npz')
    for i in range(n):
        panel = sample(16,i,0)
        for k,v in enumerate((first['early'][i],checks['c'][i])):
            counts = forecast(v,extra['w'][i],16,panel)
            want = extra['out'][i,1,k][:,[1,3,9,8]]
            np.testing.assert_array_equal(counts,want)
        if i<len(lag['first16']):
            for j,v in enumerate(lag['first16'][i]):
                m,_ = decision(v,16,'M',panel)
                np.testing.assert_allclose(m,lag['scores'][i,j,[0,1,4,5]],atol=1e-12,rtol=1e-12)
        for j in (0,2,3,4,5,6,7,8,9,12,13,18):
            m,_ = decision(grid['w'][i,j],16,'M',panel)
            np.testing.assert_allclose(m,grid['scores'][i,j,[0,1,4,5]],atol=1e-12,rtol=1e-12)
    print('All timing controls independently matched',min(n,16))
    print('Independent +32 changed mistakes J/C and 12 redraw routes matched',n)


if __name__=='__main__':
    if sys.argv[1]=='pack':
        pack()
    else:
        audit(int(sys.argv[1]))
