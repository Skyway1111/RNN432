"""Second forward implementation and direct support test in floating point on every large case."""
from io import BytesIO
import sys
from time import process_time

import numpy as np
import torch

from data import HERE,ROOT,draw,models
from run import SPECS

torch.set_num_threads(1)


def test(fp,z,O,y,lo,hi):
    tag = fp.read(1)[0]
    if tag==0:
        return 1,np.zeros(16),0
    if tag==1:
        fraction = np.frombuffer(fp.read(128),'<f8')
        assert np.max(abs(fraction))<=1.
        return 1,fraction*hi,0
    if tag==2:
        gate,cell = divmod(fp.read(1)[0],4)
        upper,lower = hi.copy(),lo.copy()
        cut = -z[cell,gate]
        assert lo[gate]-1.e-10<=cut<=hi[gate]+1.e-10
        upper[gate]=lower[gate]=cut
        a,x,m = test(fp,z,O,y,lo,upper)
        b,v,n = test(fp,z,O,y,lower,hi)
        assert a==b==-1
        return -1,max(x,v),m+n
    assert tag>3
    size = tag-3
    keys = np.frombuffer(fp.read(size),np.uint8)
    weights = np.frombuffer(fp.read(8*size),'<f8')
    assert weights.min()>=0 and weights.sum()>0
    payoff = np.zeros((4,10))
    for label,w in zip(keys.tolist(),weights):
        cell,r = divmod(label,9)
        target = y[cell]
        payoff[cell,target] += w
        payoff[cell,r+int(r>=target)] -= w
    # From class payoffs to hidden payoffs. Independently price each allowed position.
    knots = np.concatenate([lo[None],hi[None],np.maximum(lo,np.minimum(hi,-z))])
    h = np.maximum(0.,z[None]+knots[:,None])
    best = np.einsum('kcu,cu->ku',h,payoff@O).max(0).sum()/weights.sum()
    assert best<0
    return -1,best,1


def cross_single(z,O,y,rad):
    out = []
    rows = np.arange(len(z))[:,None],np.arange(4)
    for unit in range(16):
        h = np.maximum(z,0.)
        h[:,:,unit]=0.
        logits = h@O.T
        a = logits[*rows,y][:,:,None]-logits
        a[*rows,y]=1.
        b = O[y,unit,None]-O[:,unit]
        critical = -np.divide(a,b,out=np.zeros_like(a),where=b!=0)-z[:,:,unit,None]
        lo = np.where((a<=0)&(b>0),critical,-np.inf).max((1,2))
        hi = np.where(b<0,critical,np.inf).min((1,2))
        ok = ((b>0)|(a>0)).all((1,2))
        out.append(ok&(np.maximum(lo,-rad[:,unit]) < np.minimum(hi,rad[:,unit])))
    return np.array(out).T


def verify(mode,ws,n):
    with np.load(HERE/(mode+'.npz')) as f:
        proofs,cuts,stats,counts,details,box = (f[k] for k in ('proofs','cuts','stats','counts','details','box'))
    if mode=='main':
        singles = np.load(HERE/'onegate.npz')['gates']
        other = BytesIO(np.load(HERE/'resolve.npz')['proofs'].tobytes())
    start = process_time()
    totals = np.zeros(4,int)
    error = np.zeros(2)
    for i in range(n):
        p,x,labels,_ = draw(ROOT+(4000 if mode=='repeat' else 0)+i,64)
        inputs = torch.tensor([[list(row)+[end] for row in pair for end in ends] for pair,ends in zip(p,x)])
        y = inputs.topk(2,dim=-1).indices[:,:,1].numpy()
        np.testing.assert_array_equal(y,labels)
        fp = BytesIO(proofs[cuts[i]:cuts[i+1]].tobytes())
        for age in range(3):
            sel = [(j,s) for j,(a,s,_) in enumerate(SPECS[mode]) if a==age]
            if not sel:
                continue
            w = torch.from_numpy(ws[i,age])
            a,R,O = w[:16],w[16:272].view(16,16),w[272:].view(10,16)
            r = torch.zeros(64,4,16,dtype=w.dtype)
            for token in inputs.unbind(-1)[:-1]:
                r = torch.nn.functional.linear((r+token[:,:,None]*a).relu(),R)
            z = r+inputs[:,:,-1,None]*a
            radii = [((s/8)*abs(r[:,0]-r[:,2])).numpy() if s else np.broadcast_to(box[i],(64,16)) for j,s in sel]
            changes = np.zeros((len(sel),64,16))
            signs = np.zeros((len(sel),64),int)
            for k in range(64):
                for l,(j,s) in enumerate(sel):
                    original = counts[i,k,j,0]
                    reader = fp
                    if original==0:
                        assert mode=='main' and fp.read(1)==b'\x03'
                        reader = other
                    rad = radii[l][k]
                    sign,val,num = test(reader,z[k].numpy(),O.numpy(),y[k],-rad,rad)
                    assert sign==original or (original==0 and sign==-1)
                    signs[l,k] = sign
                    if sign==1:
                        changes[l,k] = val
                        totals[0] += 1
                    else:
                        totals[1] += 1
                        totals[2] += num
                        if original:
                            error[1] = max(error[1],abs(val-details[i,k,j,6]))
            for l,(j,s) in enumerate(sel):
                scores = torch.nn.functional.linear((z+torch.from_numpy(changes[l])[:,None,:]).relu(),O)
                true = scores.gather(-1,torch.from_numpy(y[:,:,None])).squeeze(-1)
                scores.scatter_(-1,torch.from_numpy(y[:,:,None]),-torch.inf)
                gap = (true-scores.amax(-1)).amin(-1).numpy()
                ok = signs[l]>0
                assert np.array_equal(gap>0,ok)
                error[0] = max(error[0],np.max(abs(gap[ok]-details[i,ok,j,6]),initial=0.))
                if mode=='main':
                    np.testing.assert_array_equal(cross_single(z.numpy(),O.numpy(),y,radii[l]),singles[i,:,j])
                    totals[3] += 64*16
        assert not fp.read()
    if mode=='main' and n==len(ws):
        assert not other.read()
    print(mode,'torch direct successes, impossibilities, FP64 dual leaves, single-gate checks',
          totals,'max margin and support errors',error,'CPU',round(process_time()-start,3))
    assert error.max()<1.e-8


if __name__=='__main__':
    _,ws = models()
    for study in ['main','repeat']:
        verify(study,ws,3 if 'quick' in sys.argv else len(ws))
