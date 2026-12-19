"""Small independent implementations for the midpoint forecast and the edit."""
import sys

import numpy as np

from base import Cases, NAMES, Net, archive, net, zoo
from forecast import cuts, predict, rms


def reparam(w):
    rng = np.random.default_rng(936001)
    p = rng.permutation(16)
    d = 2.**rng.integers(-4,5,size=16)
    return Net(w.a[p]*d, w.R[p][:,p]*d[:,None]/d, w.O[:,p]/d)


def check_forecast():
    arms = archive()
    q = Cases(936002,256)
    peak = 0
    for w in [zoo(name) for name in NAMES] + [net(arms,'N64',813000)]:
        y = predict(w,[q])
        np.testing.assert_allclose(y,predict(reparam(w),[q]), atol=3e-10,rtol=1.e-10)
        for c in cuts(w,q,rms(w)):
            estimated = c.predict()
            for i in range(32):
                expected = []
                for end in [q.low[i,3], q.high[i,3]]:
                    h = c.c[i].copy()
                    tangent = np.stack([c.e[i],c.uniform[i],c.d[i]])
                    for x in [*q.low[i,c.j+1:3],end]:
                        h = (w.R @ h.T).T + x*w.a
                        tangent = np.einsum('ij,bkj->bki',w.R,tangent) * (h>0)
                        h = h.clip(0)
                    expected.append(tangent @ (w.O[q.a[i]]-w.O[q.b[i]]))
                l,r = expected
                test = np.r_[(r-l)[:2] @ [1,-1],np.mean(abs(np.stack([l[2],r[2]]))),r[2]-l[2]]
                peak = max(peak,abs(test-estimated[i]).max())
                np.testing.assert_allclose(test,estimated[i],atol=5e-11)
    print('Midpoint independent forward tangent, permutation/rescaling on 7 models, max diff',peak)




def audit(w,q,detail=True):
    """Torch RNN with ordinary complete inputs and the registered intervention."""
    import torch
    from causal import labels, resume, shams, score
    model = torch.nn.RNN(1,16,bias=False,nonlinearity='relu',batch_first=True,dtype=torch.float64)
    model.weight_ih_l0.data.copy_(torch.from_numpy(w.a[:,None]))
    model.weight_hh_l0.data.copy_(torch.from_numpy(w.R))
    read = torch.from_numpy(w.O)
    peak = 0
    rng = np.random.default_rng(936007)
    def tensor(x):
        return torch.from_numpy(np.ascontiguousarray(x))
    with torch.no_grad():
        for c in cuts(w,q,rms(w)):
            x = np.tile(np.concatenate([q.x, np.repeat(q.low[:,None],2,1)],2)[:,None,:,None],(1,2,1,2,1))
            x[:,1,:,:,6+c.j] = q.high[:,c.j,None,None]
            x[:,:,:,1,9] = q.high[:,3,None,None]
            y = x.argsort(axis=-1)[...,-2]
            assert np.array_equal(y,labels(c))
            seq = tensor(x).view(-1,10,1)
            hidden,_ = model(seq)
            clean = (hidden[:,-1] @ read.T).view(*y.shape,10).numpy()
            after = hidden[:,6+c.j].view(*y.shape,16)
            diff = after[:,:,[0]]-after[:,:,[1]]
            shrink = diff.abs().amin(1,keepdim=True)/diff.abs()
            shrink.nan_to_num_(nan=1.)
            target = after.lerp(after.flip(2),(1-shrink)*.5)
            def verify(obs,z):
                nonlocal peak
                np.testing.assert_allclose(obs,z,atol=1e-10)
                peak = max(peak,abs(obs-z).max())
            verify(clean,resume(c,0))
            masks = [(c.e,target)]
            if detail:
                for e in [c.uniform,*shams(c,rng)]:
                    delta = tensor(e)[:,:,None,None]*torch.tensor([1.,-1.])[None,None,:,None,None]
                    masks.append((e,after-delta))
            for e,edited in masks:
                assert torch.all(edited>=after.amin(2,keepdim=True)-1.e-11)
                assert torch.all(edited<=after.amax(2,keepdim=True)+1.e-11)
                _,last = model(seq[:,7+c.j:],edited.reshape(1,-1,16).contiguous())
                direct = (last[0] @ read.T).view(*y.shape,10).numpy()
                verify(direct,resume(c,e))
                out = score(c,e,y)
                d = []
                for i in range(len(x)):
                    m = direct[i,:,:,:,q.a[i]]-direct[i,:,:,:,q.b[i]]
                    d.append((m[0,0,1]-m[0,1,1]-m[0,0,0]+m[0,1,0]-
                              m[1,0,1]+m[1,1,1]+m[1,0,0]-m[1,1,0])/2)
                verify(np.asarray(d),out.D())
                assert np.array_equal(out.win,direct.argmax(-1))
    return peak


def check_edges():
    from block import interventions
    from controls import panel, stages
    from veto import probe
    q = panel(936014,512,8)
    peak = 0
    for t in [65536,131072,1048576]:
        w = zoo('s2',t)
        c = stages(w,q,rms(w))[0]
        scored = interventions(c)
        h = np.zeros((len(q.a),2,16))
        for v in np.moveaxis(q.x,2,0):
            h = np.maximum(np.einsum('ij,noj->noi',w.R,h)+v[...,None]*w.a,0)
        low,high = [(np.einsum('ij,noj->noi',w.R,h)+x[:,None,None]*w.a).clip(0)
                    for x in [q.low[:,2],q.high[:,2]]]
        dl = low-low[:,::-1]
        dh = high-high[:,::-1]
        excess = np.sign(dl)*(abs(dl)-abs(dh)).clip(0.)
        r = [0,3,6]
        def margin(base,arm):
            donor = base.copy()
            if arm in ('Z','B','M','C'):
                donor[:,:,15] = low[:,:,15]
            if arm=='K':
                donor[:,:,r] -= .5*excess[:,:,r]
            if arm in ('B','P'):
                donor[:,:,r] += excess[:,:,r].clip(0)
                assert np.all(donor>=np.minimum(high,low)-1.e-11)
                assert np.all(donor<=np.maximum(high,low)+1.e-11)
            if arm=='M':
                donor[:,:,r] += (-excess[:,:,r]).clip(0)
            if arm=='C':
                donor[:,:,r] += abs(excess[:,:,r])/(2**.5)
            z = []
            for x in [q.low[:,3],q.high[:,3]]:
                out = []
                for j in range(16):
                    states = donor if j in r else base
                    out.append((states@w.R[j]+x[:,None]*w.a[j]).clip(0))
                z.append(np.stack(out,-1)@w.O.T)
            gain = z[1]-z[0]
            i = np.arange(len(h))
            u = gain[i,:,q.a]-gain[i,:,q.b]
            return (u[:,0]-u[:,1])/2
        g0 = margin(low,'raw')
        g1 = margin(high,'raw')
        for arm in ['G0','G1','K','P','Z','B','M','C']:
            measured = g0 if arm=='G0' else g1 if arm=='G1' else (
                g0-margin(low,arm) if arm=='K' else margin(high,arm)-g1)
            np.testing.assert_allclose(measured,scored[arm],atol=1.e-10)
            peak = max(peak,abs(measured-scored[arm]).max())
        original = probe(c)
        altered = reparam(w)
        again = probe(stages(altered,q,rms(altered))[0])
        for k in original:
            if k!='j':
                np.testing.assert_allclose(original[k],again[k],atol=1.e-9)
    print('Independent 12-edge and equivariance checks s2 3 times, max discrepancy',peak)


if __name__ == '__main__':
    check_forecast()
    check_edges()
    q = Cases(936005,64)
    arms = archive()
    ws = [zoo(name) for name in NAMES]+[net(arms,'N64',813000)]
    if '--heldout' in sys.argv:
        from fresh import FILE, unpack
        ws += [net(arms,'N64',s) for s in range(813016,813064)]
        with np.load(FILE) as f:
            ws.extend(unpack(f['end']))
    print('Full native Torch RNN, direct y, componentwise range, all orders and matched edits',
          len(ws),'models max error',max(audit(w,q) for w in ws))
