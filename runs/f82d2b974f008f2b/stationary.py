"""With no updates at all, how opposed are the two roles on fresh Gaussian inputs?"""
import sys
from train import *
from grade import raw


def frozen(d,i,j):
    op = kernel(d)
    src = raw(d,i,'live',j)['w'][:,:,[0,2]]
    cut = raw(d,i,'cut',j)['state']
    g,k,_,q = src.shape
    anchor = np.broadcast_to(cut[:,None,None,0],(g,1,2,q))
    w = t.tensor(np.concatenate((anchor,src),1).reshape(g,-1,q),device='cuda')
    cuts = t.full(w.shape[:2],NS[d]-1,dtype=t.int32,device='cuda')
    seed = BASE+7001+{(16,10):0,(4,3):100,(16,3):200}[d,NS[d]]+i//GROUP
    t.cuda.manual_seed(seed)
    rows = []
    for _ in range(128):
        x = t.randn(g,B,NS[d],device='cuda')
        _,e,_,f = gradient(op,x,w,cuts).split(dimensions(d),-1)
        rows.append(t.stack([e,f],2))
    history = t.stack(rows).reshape(128,g,k+1,2,2,d*d)
    align = pressure(history)
    e,f = history.double().sum(0).unbind(-2)
    cancellation = -2*dot(e,f)/(dot(e,e)+dot(f,f)).clamp_min(1e-30)
    assert t.equal(e[:,0,0],e[:,0,1]) and t.equal(f[:,0,0],f[:,0,1])
    return dict(fixed=align.cpu().numpy(),cancel=cancellation.cpu().numpy(),
                mean_grad=t.stack((e[:,0,0],f[:,0,0]),1).cpu().numpy()/128)


def assess(d):
    groups = []
    for i in range(0,COUNT,GROUP):
        samples = [frozen(d,i,j) for j in range(len(AGES))]
        groups.append({k:np.stack([s[k] for s in samples],1) for k in samples[0]})
    out = {k:np.concatenate([a[k] for a in groups]) for k in groups[0]}
    # Recreate the first eight paired batches to check independently with CPU autograd.
    t.cuda.manual_seed(source(d,0,2))
    x = t.stack([t.randn(GROUP,B,NS[d],device='cuda')[:2] for _ in range(8)]).cpu().numpy()
    ref = raw(d,0,'live',1)
    np.testing.assert_array_equal(x[-1][:,[0,511,1023]],ref['x'][:2,0])
    save(HERE/f'fixed{tag(d)}.npz',**out,batches=x,check=ref['w'][:2,0])
    resources()


if __name__=='__main__':
    assess(int(sys.argv[1]))
