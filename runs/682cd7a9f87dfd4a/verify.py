"""Stock recurrent module, complement probabilities and explicit final-step grafts."""
import os
import sys
from time import monotonic

import torch as th
from scipy.special import ndtr

from blocks import MAP,cat,read
from score import FID,PAIR,Panel,SHIFTS,evaluate
from spec import *

th.set_num_threads(1)
th.manual_seed(DEV+250)
assert not os.getenv('CUDA_VISIBLE_DEVICES')


def inputs(seed,n=4096):
    def pair(i):
        return np.vstack([np.random.default_rng(seed+s).normal(size=(n,10)) for s in (i,i+1)])
    x = pair(10)
    z = pair(12)
    second,first = np.argsort(z,axis=1)[:,-2:].T
    ix = np.arange(len(z))
    perm = np.tile(np.arange(10),(len(z),1))
    perm[ix,first],perm[:,8] = 8,first
    slot = np.where(second==8,first,second)
    perm[ix,slot],perm[:,9] = perm[:,9].copy(),second
    h = z[ix[:,None],perm]
    s = h[:,[0,1,2,3,4,5,6,7,9,8]]
    p = Panel(n,seed=seed)
    np.testing.assert_array_equal(np.stack((h,s,x)),np.stack((p.h,p.s,p.x)))
    return th.tensor(np.concatenate((h,s,x)))


def strict(z,klass):
    top,ix = z.topk(2,dim=1)
    return (top[:,0]>top[:,1])&(ix[:,0]==klass)


def outcome(z,hidden,target):
    h,s,i = strict(z,target).view(3,-1)
    hp,sp,_ = hidden.view(3,-1)
    return np.array([v.double().mean().item() for v in [h,s,h&s,hp>0,sp==0,i]])


@th.inference_mode()
def verify(weights,sites,scores,arms,graft=None,seed=TEST,allarms=False,panel_n=4096):
    rnn = th.nn.RNN(1,16,nonlinearity='relu',batch_first=True,bias=False).double()
    x = inputs(seed,panel_n)
    size = len(x)//3
    iid = x[-size:]
    target = x.topk(2,dim=1).indices[:,1]
    y = th.cat((th.ones_like(target[:size])*9,th.ones_like(target[:size])*8,target[-size:]))
    assert th.equal(y,target)
    prob = th.special.ndtr(-th.nn.functional.pad(iid[:,:9],(1,0)).cummax(1).values)
    fields = [FID.index(k) for k in ['accH','accS','joint','openH','closedS','acc']]
    worst,nchecks = 0.,0
    for b,(ws,j) in enumerate(zip(weights,sites[:,0])):
        for k,(w,name) in enumerate(zip(ws,arms)):
            if not allarms and name not in ('N','A','B','U','V','CEh','CEs'):
                continue
            a,r,o = map(th.tensor,unpack(w))
            rnn.weight_ih_l0.copy_(a[:,None])
            rnn.weight_hh_l0.copy_(r)
            hs,last = rnn(x[...,None])
            z = last[0]@o.T
            expected = scores[b,k]
            obs = outcome(z,last[0,:,j],target)
            np.testing.assert_array_equal(obs,expected[fields])
            offset = th.nn.functional.pad(hs[-size:,:-1]@r[j],(1,0))
            opened = th.special.ndtr(offset/a[j].abs()) if a[j] else (offset>0).double()
            both = th.minimum(opened,prob) if a[j]>0 else (opened+prob-1).clamp(min=0)
            err = (opened+prob-2*both).mean().item()
            worst = max(worst,abs(expected[FID.index('e')]-err))
            if name=='U' and graft is not None:
                grafted = r.clone()
                grafted[j,j] = float(ws[0,16+17*j])
                h = th.relu(hs[:,8]@grafted.T+x[:,9,None]*a)
                observed = outcome(h@o.T,h[:,j],target)
                np.testing.assert_array_equal(graft[b,0,SHIFTS.index('transfer'),:6],observed)
            nchecks+=1
    print('independent RNN checks, max absolute threshold error',nchecks,worst)
    assert worst<5e-13


def smoke():
    z = read('dev',0)
    w,sites = z['w'][:1,:,-1],z['sites'][:1]
    obs,patch = evaluate(w,sites,Panel(seed=DEV+300),ARMS,True)
    verify(w,sites,obs,ARMS,patch,DEV+300,True)


def audit(stage,i,n):
    from blocks import SUPPLEMENT
    from readout import CROSS
    from output import OUT
    arms = {**MAP,'moments':SUPPLEMENT,'output':OUT,'cross':CROSS}[stage]
    with np.load(HERE/'cut.npz') as archive:
        sites = archive['sites'][i:i+n]
    with np.load(HERE/f'{stage}.npz') as z:
        w = z['w'][i:i+n]
        graft = z['graft'][i:i+n] if 'graft' in z else None
        if stage=='cross':
            sites = z['sites'][i:i+n].repeat(2,axis=0)
            w = w.reshape(-1,len(CROSS),432)
            s = np.load(HERE/'cross_scores.npy')[i:i+n].reshape(-1,len(CROSS),len(FID))
        else:
            s = z['scores'][i:i+n]
        assert w.shape==(len(sites),len(arms),432) and s.shape==(*w.shape[:2],len(FID))
        print('full endpoint audit',stage,i,len(w),len(arms))
        verify(w,sites,s,arms,graft,allarms=True)


if __name__=='__main__':
    start = monotonic()
    if sys.argv[1]=='smoke':
        smoke()
    elif sys.argv[1]=='young':
        from early import EARMS,AGES
        n = int(sys.argv[2])
        w = np.load(HERE/'early.npz')['w'][:n,:,:,-1]
        scores = np.load(HERE/'early_scores.npy')[:n]
        sites = np.load(HERE/'early_forecast.npz')['sites'][:n]
        for k,age in enumerate(AGES):
            print('early endpoint audit',age,n,len(EARMS))
            verify(w[:,k],sites[:,k],scores[:,k],EARMS,seed=TEST+70,allarms=True,panel_n=2048)
    elif sys.argv[1]=='cache':
        stage = sys.argv[2]
        first,n = map(int,sys.argv[3:5])
        for i in range(first,first+n,32):
            data = read('score'+stage,i)
            site = read('forecast',i)['sites']
            verify(data['w'],site,data['scores'],MAP[stage],data.get('graft'))
    else:
        audit(sys.argv[1],*map(int,sys.argv[2:4]))
    print('audit seconds',round(monotonic()-start,3))
