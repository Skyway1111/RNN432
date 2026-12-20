"""Compare one projected step at full age with stock Torch and a KKT solve."""
from train import *

def check(age):
    n = 4
    s = read(file('devstate',n,age))['s']
    d = read(file('devdesign',n,age))
    c = Chain(n,len(ARMS))
    c.reset(s,age,DEV+930+AGES.index(age),d)
    pre = c.state()
    c.advance(1,True)
    post = c.state()
    g = gradient(c.op,c.x,cuda(pre[:,:,0].copy())).cpu()
    raw = th.nn.Parameter(th.tensor(pre[:,:,0].copy()))
    lr = float(.01*min(1.,age/16384)*.01**(2.*age/2**20))
    opt = th.optim.AdamW([raw],lr=lr,weight_decay=.001,foreach=False)
    state = opt.state[raw]
    state.update(step=th.tensor(float(age)),exp_avg=th.tensor(pre[:,:,1]),exp_avg_sq=th.tensor(pre[:,:,2]))
    raw.grad = g
    opt.step()
    expected = raw.detach().numpy().astype(float)
    # Independent KKT solution. Use the design's gradients and covariance only.
    for i in range(n):
        cov = d['cov'][i]
        R = cov+np.eye(16)*RIDGE*cov.trace()/16
        gd,gt,gm = d['g'][i].reshape(3,160)
        for j,name in enumerate(ARMS):
            if not d['delta'][i,j].any() or name[0]=='p':
                continue
            key = name[-1]
            if key in 'dt':
                A = np.stack([gd,gt])
            elif key in 'DTM':
                A = np.stack([dict(D=gd,T=gt,M=gm)[key]])
            else:
                A = d['p'][i,j,:1]
            U = np.linalg.solve(R,A.reshape(-1,16).T).T.reshape(A.shape)
            extra = expected[i,j,272:]-expected[i,0,272:]-d['delta'][i,j]
            expected[i,j,272:] -= U.T@np.linalg.solve(A@U.T,A@extra)
    diff = np.array([abs(expected-post[:,:,0]).max(),
                     abs(state['exp_avg'].numpy()-post[:,:,1]).max(),
                     abs(state['exp_avg_sq'].numpy()-post[:,:,2]).max()])
    print('stock/KKT',age,'max W,m,v',diff)
    assert diff[0]<3e-6
    np.testing.assert_allclose(state['exp_avg'].numpy(),post[:,:,1],atol=1e-6,rtol=1e-6)
    np.testing.assert_allclose(state['exp_avg_sq'].numpy(),post[:,:,2],atol=1e-6,rtol=1e-6)

if __name__=='__main__':
    for age in AGES:
        check(age)
    resources()
