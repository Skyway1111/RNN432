"""Test coherent training force against opposite and balanced-gradient controls."""
from copy import deepcopy
import sys
from time import process_time

import numpy as np
import torch

from az import zoo
from az.field import unpack
from lesson import evaluate
from tilt import association
from triples import COUNT,DEN,Results,SAVE,answer,digest,file,groups,normal,stamp

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
AGE = 3072
STEPS = 128
ARMS = ('N','V+','V-','L+','L-','C+','C-')


def resume(snapshot,age):
    net,opt,lr = state = zoo.training(zoo.initialize(1937898))
    row = torch.tensor(snapshot,dtype=torch.float32)
    torch.nn.utils.vector_to_parameters(row[0],net.parameters())
    for p,m,v in zip(net.parameters(),*(u.split([p.numel() for p in net.parameters()]) for u in row[1:])):
        opt.state[p].update(step=torch.tensor(float(age)), exp_avg=m.view_as(p), exp_avg_sq=v.view_as(p))
    lr.last_epoch = age
    opt.param_groups[0]['lr'] = lr.base_lrs[0]*lr.lr_lambdas[0](age)
    return state


def continuation():
    state = zoo.training(zoo.initialize(1937898))
    gen = torch.Generator().manual_seed(1937899)
    for i in range(35):
        x = torch.randn((1024,10),generator=gen)
        y = x.sort(1).indices[:,-2]
        if i==30:
            other=resume(zoo.snapshot(state),i)
        zoo.update(state,x,y)
        if i>=30:
            zoo.update(other,x,y)
            np.testing.assert_array_equal(zoo.snapshot(state),zoo.snapshot(other))
    print('exact resumed updates',5)


def passes(net,x):
    a,r,o = net.parameters()
    states,h = net[0](x[...,None])
    pre = states[:,-2]@r.T + x[:,9:]*a.T
    return h[0]@o.T,pre,o


def step(state,x,y,target,arm,sign):
    if arm=='N':
        zoo.update(state,x,y)
        return
    net,opt,lr=state
    opt.zero_grad(set_to_none=True)
    z,s,o=passes(net,x)
    h=s if arm.startswith('L') else s.abs()
    dose = 1 if arm[1]=='+' else -1
    if arm[0]=='C':
        dose*=int(sign)
    force = ((h@o.T)*target).sum()/len(x)/2
    (torch.nn.functional.cross_entropy(z,y)-dose*force).backward()
    opt.step()
    lr.step()


def tangent(state,design,age=AGE,directions=None):
    x,t=design
    net,opt,_=state
    p=deepcopy(net).double()
    z,s,o=passes(p,x)
    rms=(z-z.mean(1,keepdim=True)).square().sum(1).mean().sqrt()
    def grad(loss):
        v=torch.autograd.grad(loss,p.parameters(),retain_graph=True)
        return torch.cat([q.flatten() for q in v]).numpy()
    g=grad((z*t).sum()/len(x)/DEN[0]/rms)
    v=grad(((s.abs()@o.T)*t).sum()/len(x)/2)
    l=grad(((s@o.T)*t).sum()/len(x)/2)
    scale = opt.param_groups[0]
    m=zoo.snapshot(state)[2]
    diag=1/(np.sqrt(m/(1-scale['betas'][1]**age))+scale['eps'])
    if directions is not None:
        directions.update(V=diag*v,L=diag*l)
    return dict(AdamV=(g*diag)@v,AdamL=(g*diag)@l,rawV=g@v,rawL=g@l)


def test(snapshot,drive,noise,data,design):
    state=resume(snapshot,AGE)
    np.testing.assert_array_equal(zoo.snapshot(state),snapshot)
    result=tangent(state,design)
    models={arm:resume(snapshot,AGE) for arm in ARMS}
    g=torch.Generator().manual_seed(drive)
    coin=np.random.default_rng(noise).permutation(np.tile([1,-1],STEPS//2))
    for j,k in enumerate(coin):
        x=torch.randn((1024,10),generator=g)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        t=torch.from_numpy(groups(x.numpy())[:,0]).float()
        for name,m in models.items():
            step(m,x,y,t,name,k)
    v,_=evaluate(unpack(snapshot[0],16,10),data)
    for key in ('Z9','Z10','acc','choice9'):
        result['initial.'+key]=v[key]
    for name,m in models.items():
        now=zoo.snapshot(m)
        print('continuation',drive,noise,name,digest(now),digest(coin))
        v,c=evaluate(unpack(now[0],16,10),data)
        if name=='N':
            native=c
        for key in ('Z9','Z10','I9','acc','choice9','choice10'):
            result[name+'.'+key]=v[key]
        result[name+'.drift']=np.linalg.norm(now[0]-snapshot[0])
        result[name+'.changed']=np.mean(native!=c)
    return result


def summarize(rows):
    b=Results(len(rows))
    def get(name):
        return np.array([v[name] for v in rows])
    def diff(key):
        def arm(name):
            return get(name+'.'+key)
        sham=(arm('C+')+arm('C-'))/2
        v=(arm('V+')-arm('V-'))/2
        l=(arm('L+')-arm('L-'))/2
        return {'V+-C':arm('V+')-sham, 'C-V-':sham-arm('V-'),
                'C-N':sham-arm('N'),'V+minusV-':2*v,
                'Vhalf':v,'Lhalf':l,'Vhalf-Lhalf':v-l,
                'V+minusN':arm('V+')-arm('N'),'NminusV-':arm('N')-arm('V-')}
    for k in ('AdamV','AdamL','rawV','rawL'):
        b.report('force.'+k,get(k))
    b.report('force.AdamV-AdamL',get('AdamV')-get('AdamL'),0.)
    for key in ('Z9','Z10','I9','acc','choice9','choice10','drift','changed'):
        for k,v in diff(key).items():
            bound=None
            if key=='Z9' and k in ('V+-C','C-V-','Vhalf-Lhalf'):
                bound=.0002
            if key=='choice9' and k=='V+minusV-':
                bound=0.
            b.report('force.'+key+'.'+k,v,bound)
    d = diff('Z9')
    v,c=d['Vhalf'],d['C-N']
    samples=v[b.draws].mean(1)-abs(c[b.draws].mean(1))
    lo,hi=np.quantile(samples,[.025,.975])
    print('force.coherent-minus-absolute-mean-drift',v.mean()-abs(c.mean()),lo,hi,
          'PASS >0' if lo>0 else 'MISS >0')
    for key in ('AdamV','AdamL','rawV','rawL','initial.Z9','initial.Z10','initial.acc','initial.choice9'):
        association(b,key+'.response',get(key),v,0. if key=='AdamV' else None)


def run(dev):
    continuation()
    g=1937900 if dev else 1931300
    x = normal(g,65536)
    data=x,groups(x,True),answer(x)
    x = normal(g+1,32768)
    design=torch.tensor(x),torch.from_numpy(groups(x)[:,0])
    print('signs',g,g+1,digest(*data),digest(*design),'updates',STEPS)
    rows=[]
    for i in range(1 if dev else COUNT):
        start=process_time()
        with np.load(SAVE/'split0.npz' if dev else file(i)) as f:
            snap=f['N3072']
        drive=(1937902 if dev else 1931100)+i
        coin=(1937903 if dev else 1931200)+i
        rec=test(snap,drive,coin,data,design)
        if i==0:
            print('force columns',*rec)
        stamp(f'force {i} {digest(snap)}',rec.values())
        print('force_cpu',i,process_time()-start)
        rows.append(rec)
    if not dev:
        summarize(rows)


if __name__=='__main__':
    run('dev' in sys.argv)
