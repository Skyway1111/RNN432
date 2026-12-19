"""Development and archive audits with stock PyTorch and independent untied gradients."""
import sys
import torch as t
from pilot import reference, check
from train import *
from az import zoo


def stock(d,age,s,x):
    net = zoo.initialize(DEV,(d,NS[d]))
    state = zoo.training(net)
    _,opt,sch = state
    sch.last_epoch = age
    opt.param_groups[0]['lr'] = float(.04/np.sqrt(d)*min(1,age/16384)*max(.01,.01**(2*age/2**20)))
    k = 0
    for p in net.parameters():
        sl = slice(k,k+p.numel())
        w,m,v = t.tensor(s[:,sl]).reshape(3,*p.shape).unbind()
        p.detach().copy_(w)
        opt.state[p].update(step=t.tensor(float(age)),exp_avg=m,exp_avg_sq=v)
        k += p.numel()
    x = t.tensor(x)
    zoo.update(state,x,x.argsort(dim=-1,stable=True)[:,-2])
    return zoo.snapshot(state)


def gradient_check(d,tr,initial,age,key):
    tr.reset(initial,age,key)
    tr.advance(1)
    xin = tr.x.cpu().numpy()
    actual = tr.state()
    err = []
    for i in range(2):
        ref = stock(d,age,initial[i],xin[i])
        err.append(abs(ref-actual[i,0,:,:ref.shape[1]]).max(1))
    peak = np.max(err,0)
    print('N stock one step max abs w,m,v',peak)
    assert peak[0]<5e-6 and peak[1]<1e-5 and peak[2]<1e-5
    tr.advance(31)
    w = tr.state()[0,:,0]
    x = t.randn(tr.g,B,NS[d],device='cuda')
    grad = gradient(tr.op,x,tr.w,tr.cuts)[0].cpu().numpy()
    errs = []
    for j,row in enumerate(w):
        ref = reference(row,x[0].cpu().numpy(),d,j==ARMS.index('D'))
        errs.append(np.linalg.norm(ref-grad[j])/np.linalg.norm(ref))
    print('32-update per-arm untied gradient max relative',max(errs))
    assert max(errs)<2e-4


def dev(d):
    check(d)
    w = init(d,DEV,GROUP)
    tr = Chain(d,('N',))
    tr.reset(w,0,DEV+201)
    start = monotonic()
    tr.advance(8192)
    print('prefix seconds',monotonic()-start)
    cut = tr.state()[:,0]
    tr.reset(cut,8192,DEV+202)
    plain = tr.frames(8192,GRID[:3])
    live = Chain(d,ARMS)
    gradient_check(d,live,cut,8192,DEV+202)
    live.reset(cut,8192,DEV+202)
    start = monotonic()
    paths = live.frames(8192,GRID[:4])
    print('512-step live timing',monotonic()-start,'norm limits',paths['errors'])
    np.testing.assert_array_equal(plain['w'][:,:,0],paths['w'][:,:3,0])
    pred = Chain(d,PREDS)
    pred.reset(cut,8192,DEV+202)
    fore = pred.frames(8192,GRID[:3])
    np.testing.assert_array_equal(fore['w'][:,:,[0,-1]],paths['w'][:,:3,[0,-1]])
    print('N and V exact across independent graphs')
    assert paths['errors'][:2].max()<2e-6
    resources()


if __name__=='__main__':
    for ds in sys.argv[1:]:
        dev(int(ds))
