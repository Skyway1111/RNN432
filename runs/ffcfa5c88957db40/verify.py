"""Short independent replay from initialization. No full-run cache required."""
import sys

import numpy as np
import torch

import check
import couple
import select_pair as sp
from az import field,zoo
from engine import HERE,evolve,prefix,draw,schedule
from experiment import N,H,stream,predict
from observe import observe
from run import SPLITS,block,digest,rows


def forward(i,t):
    init=zoo.flat(zoo.initialize(2220000+i,(4,3)))
    state=prefix(init,stream(2222000,i,t),t)
    return dict(idx=i,prefix_time=0.,**predict(state,i,t))


def column_torch(state,x,tail,signs,sites):
    net,opt,sched=zoo.training(zoo.initialize(2239900,(4,3)).double())
    sched.last_epoch=sp.AGE
    opt.param_groups[0]['lr']=schedule(sp.AGE,1)[0,0]
    params=tuple(net.parameters())
    offset=0
    for p in params:
        a,b,c=[torch.tensor(row[offset:offset+p.numel()]).reshape_as(p) for row in state]
        with torch.no_grad():
            p.copy_(a)
        opt.state[p]=dict(step=torch.tensor(float(sp.AGE)),exp_avg=b,exp_avg_sq=c)
        offset+=p.numel()
    for batch,rule in zip(x,signs):
        grads=[]
        for v in batch:
            xx=torch.from_numpy(v.T)
            logits=net[1](net[0](xx[...,None])[1][0])
            loss=torch.nn.functional.cross_entropy(logits,xx.argsort(dim=1)[:,1])
            grads.append(torch.autograd.grad(loss,params))
        for p,g in zip(params,grads[0]):
            p.grad=g
        for code,site in zip(rule,sites):
            j=int(site)-20
            a,b=(u[-1].flatten()[j] for u in grads[1:])
            params[-1].grad.flatten()[j]={1:a,-1:b,2:max(a,b),-2:min(a,b)}[int(code)]
        opt.step()
        sched.step()
    for v in tail[:,0]:
        xx=torch.from_numpy(v.T)
        zoo.update((net,opt,sched),xx,xx.argsort(dim=1)[:,1])
    return zoo.snapshot((net,opt,sched))


def independent_column(row,r):
    i,sel=int(row['idx']),int(row['selector'])
    j=int(row['column'])
    x=draw(sp.rng(i,sel,r,1),N,3)
    signs=couple.MASKS[:,:,None]*sp.coins(i,sel,r,False)[:,None]
    tail=draw(sp.rng(i,sel,r,2),H)
    native=couple.branch(row['state'],row['sites'],signs,x)
    result=evolve(native,sp.AGE+N,tail)
    errors=[]
    for branch in range(2):
        for k in range(4):
            ref=column_torch(row['state'],x,tail,signs[branch,k],row['sites'])
            errors.append(abs(ref-result[branch,k]).max())
    print('Torch triple-pool all eight paths, max error',max(errors))
    assert max(errors)<1e-7
    w=result[:,0,0]
    exact=couple.measurements(result[:,:,0],j,row['pair'])[0]
    a,b=row['pair']
    rng=sp.rng(i,sel,r,8)
    switched=0
    for _ in range(32):
        y=rng.normal(size=(16384,3))
        ok=np.ones(len(y),bool)
        winners=[]
        for u in w:
            m=field.unpack(u,4,3)
            h=field.states(m,y)[0][-1]
            ok&=(h[:,j]>0)&((h>0).sum(1)==1)
            winners.append((h@m.Wo.T).argmax(1))
        left,right=winners
        switched+=np.sum(ok & (((left==a)&(right==b))|((left==b)&(right==a))))
    print('H post-restore gaps, winners, shared mass, total U, signed D',exact)
    print('MC shared switched mass',switched/2**19)
    assert abs(switched/2**19-exact[5])<.006


def choose():
    for name in ['primary','late']:
        _,i,_=SPLITS[name]
        p=rows(block(name,'forecast',i))[0]
        o=rows(block(name,'observe',i))[0]
        yield name,i,0,digest(p),digest(o)
    p=couple.load('primary','forecast')
    o=couple.load('primary','outcome')['observed']
    # Verification only. Choose the largest measured H ray switch in the future-risk list.
    idx,r=np.unravel_index(o[:sp.K,:,1,0,5].argmax(),o[:sp.K,:,1,0,5].shape)
    yield 'column',p['idx'][idx],r,digest(rows(p)[idx]),digest(dict(measured=o[idx,r]))


def run():
    lines=(HERE/'result.txt').read_text().splitlines()
    probes=[x.split()[1:] for x in lines if x.startswith('REPLAY ')]
    assert len(probes)==3
    for name,i,r,fcast,actual in probes:
        i,r=int(i),int(r)
        print('Replay',name,i,r,flush=True)
        if name=='column':
            p=forward(i,sp.AGE)
            row=sp.enrich(dict(sp.selection(p,False)[0],state=p['state'],dev=False))
            assert fcast==digest(row)
            obs=couple.replicate(row,r,True)
            assert actual==digest(dict(measured=obs))
            independent_column(row,r)
        else:
            t=SPLITS[name][0]
            p=forward(i,t)
            assert fcast==digest(p)
            o=dict(idx=i,**observe(p,i,t))
            assert actual==digest(o)
            check.verify_geom(p,o,stream(2228000,i,t),i%3)
            check.verify_grad(p['state'],stream(2228000,i,t,1),t)
            check.train(p,o,t,i,False)
        print('forecast and complete observation match',fcast,actual,flush=True)


if __name__=='__main__':
    if '--select' in sys.argv:
        for p in choose():
            print('REPLAY',*p)
    else:
        run()
