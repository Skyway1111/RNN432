"""Independent local gradient and optimizer calculations."""
import numpy as np
from scipy.special import expit


def numpy_gradient(w, xy):
    x,y = xy
    a = w[:2]
    R = w[2:6].reshape(2,2)
    d = w[8:]-w[6:8]
    h = np.maximum(0,x[:,None]*a)
    u = np.maximum(0,h@R.T+y[:,None]*a)
    t = np.where(y<x,-1.,1.)
    dl = t*expit(t*(u@d))
    delta = dl[:,None]*(u>0)*d
    ga = delta*y[:,None]+x[:,None]*(h>0)*(delta@R)
    gr = (delta[:,:,None]*h[:,None,:]).reshape(len(x),4)
    go = u*dl[:,None]
    return np.column_stack([ga,gr,-go,go])


def torch_gradient(w, xy):
    import torch
    from torch.nn.functional import cross_entropy
    param = torch.tensor(w,requires_grad=True)
    x, y = torch.from_numpy(xy)
    a = param[:2]
    r = param[2:6].reshape(2,2)
    o = param[6:].reshape(2,2)
    h = torch.relu(x[:,None]*a)
    f = torch.relu(h@r.T+y[:,None]*a)
    cross_entropy(f@o.T,(y<x).long()).backward()
    return param.grad.numpy()


def optimizer(t,state,g,h):
    from common import rates
    w,m,v = state
    m = .9*m+.1*g
    v = .999*v+.001*h*h
    u = (m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
    return np.stack([(1-.001*rates(t))*w-rates(t)*u,m,v])


def audit_redraw(z, alt=0):
    from redraw import trial,MODES,parameters,WIDTH
    p, k = z['p'], z['k']
    row = 2+3*k
    err = []
    def check(t,before,after,x,cuts,bits,pair,cfg):
        lo,hi = cuts
        wedge = np.flatnonzero(abs(x[0]-x[1])<np.tan(WIDTH)*p*(x[0]+x[1]))
        np.testing.assert_array_equal(x[:,wedge],pair[:2,lo:hi])
        for old,new,(mask,mode) in zip(before,after,cfg):
            h = torch_gradient(old[0],x)
            native = h[row]
            batch = x.copy()
            keep = (bits[lo:hi]&mask)!=0
            batch[:,wedge[keep]] = pair[2:,lo:hi][:,keep]
            redraw = torch_gradient(old[0],batch)[row]
            g = h.copy()
            g[row] = redraw if mode&1 else native
            h[row] = redraw if mode&2 else native
            err.append(abs(optimizer(t,old,g,h)-new).max(1))
    baseline = trial(z,MODES,alt,probe=check)
    e = np.stack(err).max(0)
    assert max(e)<1.e-11
    print('torch redraw first and before last block',z['seed'],len(err),e)
    return baseline


def redraw_dev():
    import time
    import redraw as rd
    from common import old, take
    z = old(3)
    rd.library()
    tick = time.process_time()
    res = audit_redraw(take(z,0))
    print('Dev redraw CPU',time.process_time()-tick)
    print('dose',res['dose'])
    tick = time.process_time()
    rep = rd.trial(take(z,0))
    for k in res:
        np.testing.assert_array_equal(res[k],rep[k])
    print('redraw replay CPU',time.process_time()-tick)
    tick = time.process_time()
    subset = rd.trial(take(z,0),rd.POLICIES[:4])
    for key,axis in [('snaps',1),('history',1),('warm',0),('early',1)]:
        np.testing.assert_array_equal(subset[key],np.take(rep[key],range(4),axis=axis))
    print('four-arm CPU',time.process_time()-tick)


if __name__=='__main__':
    redraw_dev()


def pulse_law(w,x,scale):
    """Enumerate the exact conditional two-sign experiment on the incoming minibatch."""
    from pulse import impulse
    z = np.stack([impulse((a,b))*scale for a in (-1,1) for b in (-1,1)])
    g = torch_gradient(w,x)
    a = g+z[:,[0,3]].reshape(8,10)
    b = g+z[:,[1,2]].reshape(8,10)
    for sl in [slice(0,2),slice(6,10)]:
        np.testing.assert_allclose(np.sum(z[:,:,sl]**2,axis=2),scale**2,rtol=1.e-14)
    def gram(u):
        uv = np.column_stack([u,u**2])
        return np.cov(uv.T,bias=True)
    diff = gram(a)-gram(b)
    predicted = np.zeros_like(diff)
    for i in (0,1):
        for j in range(4):
            predicted[10+i,16+j] = scale**4/4*(1 if i==j%2 else -1)
    predicted += predicted.T
    third = lambda y:np.einsum('ni,nj,nk->ijk',y,y,y)/8
    error = np.array([abs(a.mean(0)-b.mean(0)).max(),abs(diff[:10,:10]).max(),
                      abs(third(a)-third(b)).max(),abs(diff-predicted).max()])
    assert error.max()<1e-8
    np.testing.assert_allclose(np.sort(a,axis=0),np.sort(b,axis=0),atol=1.e-12)
    return error


def torch_first(meta, stage, scale):
    import torch
    from common import B,rng,tiny,rates
    from pulse import trial,impulse
    x = rng(meta['seed'],stage).standard_normal((2,B))
    g = torch_gradient(meta['start'],x)
    variants = ['both','v','m','square']
    result = trial(meta,variants,[scale]*len(variants),stage=stage)
    error = []
    for k,delta in enumerate(impulse(meta['sign'])*scale):
        param = torch.nn.Parameter(torch.from_numpy(meta['start'].copy()))
        opt = torch.optim.AdamW([param],lr=0.,weight_decay=.001)
        param.grad = torch.from_numpy(g+delta)
        opt.step()
        state = opt.state[param]
        true = np.stack([param.detach().numpy(),state['exp_avg'].numpy(),state['exp_avg_sq'].numpy()])
        error.append(np.max(abs(result['cut'][k]-true),axis=1))
        for i,mode in enumerate(variants):
            expect = optimizer(0,np.stack([meta['start'],np.zeros(10),np.zeros(10)]),
                               g+delta if mode in ('both','m') else g,
                               g+delta if mode in ('both','v') else g)
            if mode=='square':
                expect[2] += .001*delta**2
            error.append(np.max(abs(result['cut'][4*i+k]-expect),axis=1))
    e = np.stack(error).max(0)
    assert e.max()<1.e-12
    return e


def check_erase(meta, modes, scales, stage):
    from pulse import trial
    # Independent subtraction identity for the shadow v. No retraining required to check the swap.
    q = trial(meta,modes,scales,stage=stage,dense=True)
    old = q['cut']
    drift = []
    for t,idx in ((512,0),(2048,1)):
        dest = 4*modes.index('move'+str(t))
        actual = q['saved'][idx]
        expected = actual[:4].copy()
        expected[:,2,6:] += .999**(t-1)*(old[[1,0,3,2],2,6:]-old[:4,2,6:])
        drift.append(np.max(abs(actual[dest:dest+4]-expected),axis=(0,2)))
    assert np.max(drift)<1.e-12
    return q,np.max(drift,0)


def check_choices(z,w,ref,stage):
    from behavior import analyze
    from common import rng
    pairs = [(0,1),(2,3)]
    stats,q = analyze(w,pairs)
    np.testing.assert_array_equal(stats['side'],ref)
    draws = []
    for seed,net in zip(z['seed'],w):
        x,y = rng(seed,stage).standard_normal((2,8192))
        label = (y<x).astype(int)
        a = net[:,:2]
        r = net[:,2:6].reshape(-1,2,2)
        out = net[:,6:].reshape(-1,2,2)
        h = np.maximum(0,x[:,None]*a[:,None])
        logits = np.maximum(0,h@r.transpose(0,2,1)+y[:,None]*a[:,None])@out.transpose(0,2,1)
        signs = np.sign(logits[:,:,1]-logits[:,:,0]).astype(int)
        draws.append([np.bincount(9*label+3*(signs[i]+1)+signs[j]+1,minlength=18).reshape(2,3,3)/len(x)
                      for i,j in pairs])
    diff = max(abs(np.mean(q-draws,axis=0)).ravel())
    print('iid direct vs analytic, n×8192, max abs joint cell',len(w),diff)
    assert diff<.003


def torch_path(row, raw, scale):
    """Direct batched PyTorch AdamW through 128 updates, with an edit only to gradient zero."""
    import torch
    from common import B,rng,rates
    from pulse import impulse,TIMES
    gen = rng(row['seed'],41)
    w = torch.nn.Parameter(torch.tensor(np.tile(row['start'],(5,1))))
    optimizer = torch.optim.AdamW([w],lr=0.,weight_decay=.001)
    boost = torch.from_numpy(impulse(row['sign'])*scale)
    err = []
    for t in range(128):
        optimizer.param_groups[0]['lr'] = rates(t)
        optimizer.zero_grad(set_to_none=True)
        x,y = torch.from_numpy(gen.standard_normal((2,B)))
        a = w[:,:2]
        r = w[:,2:6].reshape(-1,2,2)
        o = w[:,6:].reshape(-1,2,2)
        prev = torch.relu(a[:,None]*x[:,None])
        last = torch.relu(prev@r.transpose(1,2)+a[:,None]*y[:,None])
        logits = last@o.transpose(1,2)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1,2),(y<x).long().repeat(5))*5
        loss.backward()
        if t==0:
            w.grad[:4] += boost
        optimizer.step()
        if t+1 in TIMES:
            index = np.flatnonzero(TIMES==t+1)[0]
            err.append(np.max(abs(raw['snaps'][index]-w.detach().numpy())))
    print('autograd 5×128 W errors at 32,64,128',err)
    assert max(err)<1e-10
