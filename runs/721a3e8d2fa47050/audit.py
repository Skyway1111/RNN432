"""Independent stock AdamW, autograd, half-space intersection and full-input counts."""
import sys
import ctypes as C
from time import process_time
import numpy as np
import torch
from torch.nn import functional as F
from az import zoo
import experiment as job
from common import AGES, FIRST, HOME, CACHE, R, load, store, stream, unpack
from blocks import collect
from verify import direct, inequalities, logits, derivative_check

torch.set_num_threads(1)
IID = 32768
intersection = C.CDLL(str(CACHE/'check.so')).check
array = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
intersection.argtypes = [C.c_int] + [array]*5
intersection.restype = None

def halfspaces(w,x):
    a,r,o = unpack(w)
    h = np.zeros((16,len(x)))
    for value in x.T:
        h = np.maximum(0,r@h+np.outer(a,value))
    out = np.zeros(3)
    intersection(len(x),a,o,x,(r@h).T.copy(),out)
    return out/len(x)


def stock(i, t, state, x):
    net, opt, schedule = zoo.training(zoo.initialize(FIRST+i).double())
    j = 0
    for p in net.parameters():
        w, m, v = torch.tensor(state[:, j:j+p.numel()].copy()).reshape(3, *p.shape)
        p.data.copy_(w)
        opt.state[p] = dict(step=torch.tensor(float(t)), exp_avg=m, exp_avg_sq=v)
        j += p.numel()
    assert j == 432
    schedule.last_epoch = t
    opt.param_groups[0]['lr'] = schedule.base_lrs[0]*schedule.lr_lambdas[0](t)
    b = torch.from_numpy(x)
    y = torch.argsort(b, dim=1, stable=True)[:, -2]
    zoo.update((net,opt,schedule), b, y)
    grad = torch.cat([p.grad.ravel() for p in net.parameters()]).numpy()
    return zoo.snapshot((net,opt,schedule)), grad

def alternative(i, t, s, p, obs):
    x = job.draw(i,t,3,1024)
    after, g = stock(i,t,s,x)
    b = torch.from_numpy(x)
    y = torch.argsort(b,dim=1,stable=True)[:,-2]
    ce = np.array([F.cross_entropy(logits(torch.from_numpy(w), b), y).item() for w in p['w']])
    norms = np.linalg.norm(p['w'] - s[0], axis=1)
    edits = p['w'] - after[0]
    checks = [abs(after-p['after']).max(), abs(ce-p['loss0']).max(), np.ptp(ce),
              abs(norms-np.linalg.norm(after[0]-s[0])).max(), np.ptp(np.linalg.norm(edits,axis=1)),
              abs(edits @ g).max()]
    seq = job.draw(i, t, 6, 2, 1024)
    first = np.stack([stock(i, t+1, a, seq[0])[0] for a in job.release(p)])
    checks.append(abs(first[:,0]-obs['first']).max())
    out, grads = [], []
    for c in job.C:
        st = first.copy()
        for a in range(2):
            st[a,1,R] += .5*(1-c)*(first[1-a,1,R]-first[a,1,R])
        results = [stock(i,t+2,z,seq[1]) for z in st]
        out.append(np.stack([z[0][0] for z in results]))
        grads.append(np.stack([z[1] for z in results]))
    np.testing.assert_array_equal(grads, np.stack([grads[0]] * len(grads)))
    # Compare against stored endpoints and their exact affine interpolation.
    lo, hi = obs['endpoints']
    target = lo + job.C[:,None,None] * (hi-lo)
    checks.append(abs(np.stack(out)-target).max())
    assert max(checks) < 1.e-9, checks
    return np.array(checks), np.stack(out)

def verify(i, t, s, p, obs, rows=job.TEST_ROWS, n=IID):
    err, w = alternative(i, t, s, p, obs)
    panel = stream(i,t,7).standard_normal((rows,9))
    v = np.array([halfspaces(z, panel) for z in w.reshape(-1,432)]).reshape(5,2,3)
    if i in (0,159,7000):
        independent = np.array([inequalities(z,panel) for z in w.reshape(-1,432)]).reshape(5,2,3)
        print('max NumPy vs C++ winner intersections',i,abs(v-independent).max())
        np.testing.assert_allclose(v,independent,atol=1.e-9,rtol=0)
    measured = obs['level'][job.DOSES,:,:3]
    sign = lambda z: np.sign(z[:,0]-z[:,1])
    gaps = abs(v-measured).max((0,1))
    disagree = (sign(v) != sign(measured)).sum(0)
    assert gaps.max() < 1.e-9 and not disagree.any(), (gaps, disagree)
    iid = stream(i,t,10).standard_normal((n,10))
    mc = direct(w.reshape(-1,432),iid).reshape(5,2,3)
    return dict(stock=err, gaps=gaps, disagree=disagree, iid=mc)

def smoke():
    from train import initial, acquire
    # Unrelated pilot. j streams based at 5538000, training 5538200.
    i, t = 7000, 32768
    s = acquire(8000, initial(8000), AGES)[-1].astype(float)
    print('derivative max',derivative_check(s[0],stream(i,t,88).standard_normal((2048,10))))
    a = process_time()
    p = job.prior(i,t,s)
    print('pilot forecast CPU',process_time()-a,'residuals',p['resid'])
    for name in ('main','repeat','earlier'):
        a = process_time()
        z = job.live(i,t,job.release(p),name,p['after'])
        assert z['level'].shape == (len(job.names_for('live',name)),2,len(job.KEYS))
        print('pilot',name,'CPU',process_time()-a,'affine error',z['affine'])
        if name == 'main':
            a = process_time()
            v = verify(i,t,s,p,z)
            print('pilot check CPU',process_time()-a,'stock',v['stock'],'gaps',v['gaps'])
    assert job.PRIOR_ROWS >= 2048 and job.TEST_ROWS >= 2048

def check(count):
    d = load(HOME/'starts.npz')
    p = load(HOME/'prior_main.npz')
    z = load(HOME/'live_main.npz')
    np.testing.assert_array_equal(p['ids'],d['ids'])
    np.testing.assert_array_equal(z['ids'],d['ids'])
    def one(i):
        params = {k:p[k][i] for k in ('w','after','loss0')}
        truth = {k:z[k][i] for k in ('first','endpoints','level')}
        return verify(i,32768,d['states'][i,1].astype(float),params,truth)
    out = collect('independent',count,one)
    path = HOME/'audit.npz'
    for k in ('stock','gaps','disagree'):
        print(k,out[k].max(0))
    if count == len(d['ids']):
        store(path,ids=d['ids'],n=IID,**out)
    elif path.exists():
        ref = load(path)
        for k,v in out.items():
            np.testing.assert_array_equal(ref[k][:count], v)
        print('independent exact replay',count)

if __name__ == '__main__':
    if sys.argv[1] == 'smoke':
        smoke()
    else:
        check(int(sys.argv[1]))
