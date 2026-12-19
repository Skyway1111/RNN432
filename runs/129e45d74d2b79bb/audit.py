"""Direct full sequences, fresh torch.nn.RNN, top-two ties and CE subtraction in FP64."""
import resource
import sys
import time

import numpy as np
import torch as th
from scipy.special import ndtr,ndtri

from pack import gather,load
from score import FIELDS,SAVED
from spec import BASE,END,FIRST,SHORT,TEST

th.set_num_threads(1)


def feed(seed):
    rng = np.random.default_rng(seed)
    n = 8192
    row = np.arange(n)
    x = rng.standard_normal((n,9))
    order = np.argsort(-x,axis=1)
    a,b = order[:,0],order[:,1]
    high = ndtr(x[row,a])
    low = ndtr(x[row,b])
    last_l = ndtri(rng.random(n)*low)
    rng.random(n)
    rng.integers(1,size=n)
    last_h = ndtri(rng.uniform(high,np.ones(n)))
    samples = np.empty((2,2,n,10))
    samples[...,:9] = x
    samples[:,0,:,9] = last_h
    samples[:,1,:,9] = last_l
    for z in samples[1]:
        z[row,a],z[row,b] = x[row,b],x[row,a]
    q = th.from_numpy(samples)
    q9 = q.clone()
    q9[...,8],q9[...,9] = q[...,9],q[...,8]
    y = q.topk(2).indices[...,1]
    assert th.equal(y[0,0],th.from_numpy(a)) and th.equal(y[0,1],th.from_numpy(b))
    h,l = th.from_numpy(1-high),th.from_numpy(low)
    iid = th.tensor(np.random.default_rng(seed+2).standard_normal((32768,10)))
    return q,q9,y,th.stack((h,l)),iid


def strict(z):
    top = z.topk(2)
    return th.where(top.values[...,0]>top.values[...,1],top.indices[...,0],-1)


def pick(z,y):
    return z.gather(-1,y.unsqueeze(-1)).squeeze(-1)


def model():
    return th.nn.RNN(1,16,nonlinearity='relu',bias=False,batch_first=True).double()


@th.no_grad()
def recount(rnn,flat,panel,full=True):
    q,q9,y,mass,x = panel
    v = th.from_numpy(flat).double()
    rnn.weight_ih_l0.copy_(v[:16,None])
    rnn.weight_hh_l0.copy_(v[16:272].view(16,16))
    o = v[272:].view(10,16)

    def last(x):
        return rnn(x.reshape(-1,10,1))[1].reshape(*x.shape[:-1],16)

    h = last(q)
    z = h@o.T
    lp = z.log_softmax(-1)
    p = mass/mass.sum(0)
    logq = sum(p[j]*pick(lp,y[:,j:j+1].expand_as(y)) for j in (0,1))
    loss = ((pick(lp,y)-logq)*mass).sum(1).mean()
    values = {'Dloss':loss}
    if not full:
        return values
    weight = mass.min(0).values
    weight = weight/weight.sum()

    def joint(s,t):
        return weight@((strict(s)==t).all(0).all(0)).double()

    def conditional(match):
        return (mass*match.double().mean(0)).sum(1)/mass.sum(1)

    values['R10'] = joint(z,y)
    values['H'],values['L'] = conditional(strict(z)==y)
    old = y.flip(1)
    values['old2H'],values['oldML'] = conditional(strict(z)==old)
    d = pick(z,y)-pick(z,old)
    values['pair'] = weight@(d>0).all(0).all(0).double()
    values['I'] = weight@d.sum((0,1))
    unit = (v[:16].abs()*o[:9].std(0)).argmax()
    delta = h[0,:,:,unit]-h[1,:,:,unit]
    mixed = delta[0]-delta[1]
    read = o[y[0,0],unit]-o[y[0,1],unit]
    cap = weight@((v[unit]*read).abs()*(q[0,0,:,9]-q[0,1,:,9]))
    values['unit'] = unit
    values['G'] = (weight@(read*mixed))/cap
    cuts = []
    for s in ((-1,1),(1,1),(-1,-1)):
        edited = h.clone()
        for b in range(2):
            edited[0,b,:,unit] += s[b]*mixed/4
            edited[1,b,:,unit] -= s[b]*mixed/4
        cuts.append(joint(edited@o.T,y))
    values['Rcut'] = cuts[0]
    values['Rsham'] = (cuts[1]+cuts[2])/2
    values['R9'] = joint(last(q9)@o.T,q9.topk(2).indices[...,1])
    z = last(x)@o.T
    chosen = strict(z)
    top,y0 = x.topk(2).indices.T
    hit = (chosen==y0).double()
    values['acc'] = hit.mean()
    values['middle'] = hit[y0==9].mean()
    values['iidH'] = hit[top==9].mean()
    values['iidL'] = hit[(top!=9)&(y0!=9)].mean()
    values['tie'] = (chosen<0).double().mean()
    values['ce'] = th.nn.functional.cross_entropy(z,y0)
    sorted_x = x.argsort(descending=True)
    for j in (1,2,3):
        values['rank'+str(j)] = (chosen==sorted_x[:,j-1]).double().mean()
    values['rank4plus'] = (chosen[:,None]==sorted_x[:,3:]).any(1).double().mean()
    return values


def audit(data,start=0,stop=None):
    net = model()
    ext = [('T',0),('N',0),*[(a,SHORT) for a in END],*[(a,BASE) for a in END if END[a]==BASE]]
    immediate = [(a,1) for a in ('AC','MC','VC','BC','mC')]+[(a,64) for a in ('AC','MC','VC','BC')]
    for panel in (0,1):
        inputs = feed(TEST+panel)
        count,err = 0,0.
        start_cpu = time.process_time()
        for i in range(start,stop if stop is not None else len(data['seeds'])):
            for key in ext+immediate:
                arm,t = key
                j = SAVED.index(key)
                flat = data['w'][i,j] if t else data['src'][i,0 if arm=='T' else 5]
                ref = recount(net,flat,inputs,t==0 or t>=SHORT)
                truth = data['score'][i,panel,j]
                diff = {k:abs(u.item()-truth[FIELDS.index(k)]) for k,u in ref.items()}
                residual = max(diff.values())
                assert np.isfinite(list(diff.values())).all() and residual<=1e-9,(i,key,diff)
                count += len(diff)
                err = max(err,residual)
        print('panel',panel,'independent checks',count,'max error',err,'CPU',round(time.process_time()-start_cpu,3),
              'RSS',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))


if __name__=='__main__':
    if len(sys.argv)==1:
        audit(load())
    else:
        start,stop = map(int,sys.argv[1:])
        audit(gather(stop),start,stop)
