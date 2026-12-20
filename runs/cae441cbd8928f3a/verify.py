"""Independent all-order optimizer replay and rational checks on critical weights."""
import itertools
import sys

import numpy as np
import torch
from torch.nn import functional as fn

from az.tiny import unpack
from az.zoo import flat, initialize
from experiments.tiny_sectors import measure
from common import B, H, K, L, ORDERS, ROOT, SPAN, Y, pool, run, start
from design import FIRST

torch.set_num_threads(1)


def split_scores(w):
    """Independently partition at every gate and target root, then split at the readout root."""
    n=len(w)
    a=w[:,:2]
    r=w[:,2:6].reshape(n,2,2)
    d=w[:,8:]-w[:,6:8]
    acc=np.zeros(n)
    for s in (-1,1):
        c=(r @ np.maximum(0,s*a)[...,None])[...,0]
        knots=np.sort(np.column_stack([np.full((n,3),[-np.inf,s,np.inf]),-c/a]),axis=1)
        lo,hi=knots[:,:-1],knots[:,1:]
        mid=(lo+hi)*.5
        mid[:,0]=hi[:,0]-1
        mid[:,-1]=lo[:,-1]+1
        coeff=d[:,None,:]*(a[:,None,:]*mid[:,:,None]+c[:,None,:]>0)
        slope=(coeff*a[:,None,:]).sum(2)
        bias=(coeff*c[:,None,:]).sum(2)
        root=np.clip(np.divide(-bias,slope,out=np.zeros_like(bias),where=slope!=0),lo,hi)
        label=(mid<s)
        lower=np.where(slope!=0,slope<0,bias>0)
        upper=np.where(slope!=0,slope>0,bias>0)
        acc+=(((np.arctan(root)-np.arctan(lo))*(lower==label)
               +(np.arctan(hi)-np.arctan(root))*(upper==label)).sum(1))/(2*np.pi)
    return acc


def independent(seed, n=720, horizon=H):
    # One AdamW parameter matrix with independent rows. No prefix sharing.
    torch.set_default_dtype(torch.float32)
    w=flat(initialize(seed,(2,2)))
    order=np.array(list(itertools.permutations(range(K)))[:n])
    params=torch.nn.Parameter(torch.from_numpy(np.tile(w,(n,1))))
    opt=torch.optim.AdamW([params], lr=.04/np.sqrt(2),weight_decay=.001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda j:min(1.,j/16384)*max(.01,.01**(2*j/2**20)))
    x=pool(seed,horizon=horizon)
    scores=np.empty((horizon+1,n))
    scores[0]=split_scores(params.detach().numpy())
    for t in range(horizon):
        j,tick=divmod(t,L)
        indices=order[:,j]*L+tick if j<K else np.full(n,t)
        data=torch.from_numpy(x[indices])
        a=params[:,:2]
        r=params[:,2:6].reshape(n,2,2)
        o=params[:,6:].reshape(n,2,2)
        h=fn.relu(data[:,:,:1]*a[:,None])
        v=fn.relu(data[:,:,1:]*a[:,None]+h @ r.transpose(1,2))
        logits=v @ o.transpose(1,2)
        loss=fn.cross_entropy(logits.reshape(-1,2),data.argmin(-1).flatten(),reduction='sum')/B
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step(); sched.step()
        scores[t+1]=split_scores(params.detach().numpy())
    success=scores>=Y
    def crossing(trials,offset):
        return np.where(trials.any(0),trials.argmax(0)+offset,horizon+1)
    first=crossing(success,0)
    sustained=crossing(np.lib.stride_tricks.sliding_window_view(success,SPAN,axis=0).all(-1),SPAN-1)
    direct,_,end,*_=run(start(seed),x,ORDERS[:n],horizon=horizon)
    delta=abs(params.detach().numpy()-end[:,0]).max(1)
    print('torch independent',seed,n,horizon,'first mismatches',np.count_nonzero(first!=direct[:,1,0]),
          'sustained mismatches',np.count_nonzero(sustained!=direct[:,1,1]),
          'max |W| delta',delta.max(),'max final accuracy delta',abs(direct[:,1,4]-scores[-1]).max(),
          'min distance',abs(scores-Y).min(),flush=True)
    if seed>=FIRST:
        saved=np.load(ROOT/'tmp'/f'proof{FIRST}_{horizon}.npz')['counts'][seed-FIRST,:n,:2]
        np.testing.assert_array_equal(saved,direct[:,1,:2])
    for idx in np.flatnonzero((first!=direct[:,1,0])|(sustained!=direct[:,1,1])):
        print('independent mismatch',idx,'first T',first[idx],sustained[idx],direct[idx,1,:2],'dW',delta[idx])


def rational():
    proof=np.load(ROOT/'tmp'/f'proof{FIRST}_{H}.npz')
    all_times=proof['counts'][:,:,1]
    costs=proof['costs']
    errors=[]
    ties=[]
    for i,times in enumerate(all_times):
        seed=FIRST+i
        state,x=start(seed),pool(seed)
        success=np.flatnonzero(times<=H)
        _,j,t=costs[i,4:7]
        checks=[('nearest',int(j),[int(t)])]
        if len(success):
            for role,j in (('fast',times.argmin()), ('late',success[times[success].argmax()])):
                checks.append((role,j,[times[j]-SPAN+1, times[j]]))
        for role,j,points in checks:
            obs,_,_,trace,*_=run(state,x,ORDERS[[j]],trace=True)
            assert obs[0,1,1]==times[j]
            if role=='nearest':
                assert obs[0,1,5]==costs[i,4]
            for tick in points:
                w=trace[tick,:10]
                masses,score,mirror=measure(unpack(w))
                assert (score>=Y)==(trace[tick,10]>=Y)
                errors.append(abs(score-trace[tick,10]))
                if role!='nearest' and tick==points[0]:
                    strict=(score+mirror-masses[1])/2
                    ties.append((i,role=='late',tick,masses[0],masses[1],masses[2],score,mirror,strict))
    print('independent rational sectors',len(errors),'max discrepancy',max(errors),
          'all closest thresholds and finite extreme entry/completion checks passed')
    np.savez_compressed(ROOT/'tmp'/'rational.npz',ties=np.array(ties),errors=np.array(errors))


if __name__=='__main__':
    if sys.argv[1]=='rational':
        rational()
    else:
        independent(*map(int,sys.argv[1:]))
