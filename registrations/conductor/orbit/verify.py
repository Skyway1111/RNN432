"""Independent top-k indexing, pulse recovery and explicit edge transplants."""
import sys

import torch as th
import numpy as np
from trial import CAL, FIRST, DEV, fit, gaussian, model, reflect, trial, pulse, field


def run_torch(w, x, c, levels=None, donor=None, j=None):
    a, r, o = [th.from_numpy(q) for q in w]
    h = th.zeros((len(x),16),dtype=th.float64)
    pre = []
    for t, v in enumerate(x.T):
        drive = h @ r.T
        if levels is not None:
            drive[:,c]=-a[c]*levels[t]
        elif t==9 and donor is not None:
            edited = h.clone()
            if j is None:
                edited = donor
            else:
                edited[:,j] = donor[:,j]
            drive[:,c] = edited @ r[c]
        pre.append(drive)
        if t==9:
            last = h
        h = th.relu(drive + a*v[:,None])
    return (h @ o.T).numpy(), last, th.stack(pre)


def verify(k, pilot):
    w = model.load(k)
    rng=np.random.default_rng(882450)
    g,q = pulse(w)
    c = int(np.mean((g-1)**2,1).argmin())
    x = gaussian(DEV if pilot else FIRST)
    weights = fit(w,c,gaussian(DEV if pilot else CAL,16384))
    val, aux = trial(w,x,weights,15 if k=='s4' else None,True)
    z,v,idx,ts,bank,actual,t,d,lag,step=aux
    assert c==idx
    np.testing.assert_allclose(reflect(v)[0],x,atol=5e-11,rtol=1e-9)
    u = th.from_numpy(x)
    y,h,pre = run_torch(w,u,c)
    np.testing.assert_allclose(y,z,rtol=1e-11,atol=1e-10)
    I=th.eye(10,dtype=u.dtype)[:9]
    _,hidden,signals=run_torch(w,I,c)
    pred = -signals[-1].flip(0)/th.from_numpy(w.Wi)
    np.testing.assert_allclose(pred.numpy().T,g,rtol=1e-11,atol=1e-10)
    np.testing.assert_allclose(-pre[:,:,c]/w.Wi[c],ts,rtol=1e-10,atol=1e-10)
    levels = th.zeros_like(u.T.contiguous())
    sparse = []
    for n in range(1,10):
        a,b = th.topk(th.cat([u[:,:n],th.zeros(len(x),2,dtype=u.dtype)],1),2,1)
        t0 = b[:,0] < n
        coeff = pred[(n-1-b[t0,0]),c]
        levels[n,t0]=a[t0,1]+coeff*(a[t0,0]-a[t0,1])
        pos=th.zeros((len(x),n+2),dtype=u.dtype)
        pos.scatter_(1,b,a)
        tmp=th.zeros_like(u)
        tmp[:,9-n:9]=pos[:,:n]
        sparse.append(tmp)
    repeat = run_torch(w,u,c,levels)[0]
    np.testing.assert_allclose(repeat,bank['pulse'],rtol=1e-10,atol=1e-10)
    np.testing.assert_array_equal(repeat.argmax(1),bank['pulse'].argmax(1))
    raw = run_torch(w,th.cat(sparse),c)[2][-1,:,c].reshape(9,len(x))
    levels[1:] = -raw/w.Wi[c]
    np.testing.assert_allclose(run_torch(w,u,c,levels)[0],bank['top2'],rtol=1e-10,atol=1e-10)
    _,new,_ = run_torch(w,th.from_numpy(v),c)
    direct = run_torch(w,u,c,donor=new)[0].argmax(1)
    np.testing.assert_array_equal(direct,actual)
    for cc in ([c,15] if k=='s4' else [c]):
        for j in ([cc,27-cc] if k=='s4' else [cc]):
            edit = run_torch(w,u,cc,donor=new,j=j)[0].argmax(1)
            tag=('main/' if cc==c else 'other/')+('self' if cc==j else 'partner')
            assert np.sum(edit!=z.argmax(1)) == val[tag][0,3]
    ix = rng.permutation(16)
    f = np.exp2(rng.integers(-4,5,16))
    a,r,o=w
    ww=model.W(a[ix]*f,r[ix][:,ix]*f[:,None]/f,o[:,ix]/f)
    gs,_=pulse(ww)
    np.testing.assert_allclose(gs,g[ix],rtol=1.e-10,atol=1.e-10)
    moved=int(np.flatnonzero(ix==c)[0])
    vv=trial(ww,x,weights)
    for n in ('replace/pulse','replace/group','causal/pulse','main/self','main/others','main/rank'):
        rhs=val[n] if n!='main/rank' else val[n][:,ix]
        np.testing.assert_allclose(vv[n],rhs,rtol=1.e-10,atol=1.e-10)
    assert int(np.argmin(np.mean((gs-1)**2,1)))==moved
    print(k,c,'Torch including selected transplants, top-two, orbit and permutation/rescaling OK', flush=True)

if __name__=='__main__':
    th.set_num_threads(1)
    for key in model.NAMES:
        verify(key,sys.argv[1]=='dev')
