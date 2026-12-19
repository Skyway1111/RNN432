"""Independent ordered-cube replication and prospective recipe selection."""
from functools import lru_cache
import sys
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from cube import Cube,panel,split
from engine import CACHE,ROOT,SIGNS,LIB,evolve,groups,iid,pack,angular,start
from regional import strata
from study import FORK,END,LATE,digest,load

FIRST=1780200
SIZES={12:128,16:64}
ARMS=('plain','H+','H-','D+','D-','M+','M-','X+','X-','U+','C+','A+','B+','B-')
MODE={'H':0,'D':1,'M':2,'X':2,'U':3,'C':4,'A':5,'B':6}
FIELDS='S acc wrong_partner wrong_third CE T demand last nonlast S_low S_high S16 T_low T_high D_low D_high acc_low acc_high acc_last acc_nonlast pair16 first_switch_low first_switch_high'.split()


@lru_cache(3)
def paired_panel(shuffle=False,steps=2048,power=5):
    """Matched Gaussian crossings and both assignments of the first two inputs."""
    seed=1787050
    k=1<<power
    a,b,c=qmc.Sobol(3,scramble=True,seed=seed).random_base2(power+steps.bit_length()-1).T
    u=a**(1/3)
    t=(1-np.sqrt(b))/2
    v=u*(t+(1-2*t)*c)
    # Batch x low/high x sign x prefix-order x draw x time.
    levels=[]
    for z in (u*t,u*(1-t)):
        x=ndtri(.5+.5*np.stack([u,v,z],1)).astype(np.float32).reshape(steps,k,3)
        if shuffle and levels:
            idx=np.random.default_rng(seed+1).random((steps,k)).argsort(1)
            x=np.take_along_axis(x,idx[:,:,None],1)
        levels.append(np.stack([x,x[:,:,[1,0,2]]],1))
    x=np.stack(levels,1)[:,:,None]*SIGNS.astype(np.float32)[:,None,None,:]
    return pack(x.reshape(steps,-1,3),'P')


@lru_cache(8)
def design(k):
    if k=='D':
        return groups(1787040,2048,4,'P',False)
    if k=='H':
        return angular(1786040,128,5,'P')
    return paired_panel(k=='X')


def check():
    import torch
    from check import labels
    one=paired_panel(False,4)
    two=paired_panel(True,4)
    def canonical(data):
        blocks=data.reshape(4,5,2,8,2,-1)
        return np.take_along_axis(blocks,np.argsort(blocks[:,:1],axis=-1),axis=-1)
    np.testing.assert_array_equal(canonical(one),canonical(two))
    np.testing.assert_array_equal(one[:,3:],two[:,3:])
    assert (one[:,:3]!=two[:,:3]).mean()>.4
    rel=[]
    for data in (one,two):
        q=data[0]
        x=q[:3].T.astype(float)
        y,alt=labels(x,'P')
        np.testing.assert_array_equal(q[3:],[y,alt])
        small=x[:len(x)//2]
        big=x[len(x)//2:]
        assert (abs(small[:,2])<abs(small[:,:2]).min(1)).all()
        assert (abs(big[:,2])>abs(big[:,:2]).min(1)).all()
        assert (abs(big[:,2])<abs(big[:,:2]).max(1)).all()
        if data is one:
            np.testing.assert_array_equal(small[:,:2],big[:,:2])
        for d in SIZES:
            w=start(1651000,d)[0]
            a,r,o=[torch.tensor(z) for z in split(w)]
            r.requires_grad_(True)
            h=torch.zeros((len(x),d),dtype=torch.float64)
            for token in torch.tensor(x).T:
                h=torch.relu(h@r.T+token[:,None]*a)
            z=h@o.T
            row=np.arange(len(x))
            g=z[row,y]-z[row,alt]
            p=2*(z[row,y]-z[row,3-y-alt])
            m=torch.where(g<=p,g,p).reshape(2,8,-1)
            gd,=torch.autograd.grad(g.mean(),r,retain_graph=True)
            objective=lambda v:(torch.atan(v.min(0).values/.2)/.2).mean()
            f,b=objective(m[0]),objective(m[1])
            for mode,val in enumerate((objective(m.reshape(16,-1)),(f+b)/2,f,b,
                                        g[:len(x)//2].mean()),2):
                md,=torch.autograd.grad(val,r,retain_graph=True)
                t,u=np.zeros((2,w.size),np.float32)
                LIB.double_pressure(d,len(x),mode,w,q,t,u)
                rr=slice(d,d*(d+1))
                rel.append([np.abs(gd.numpy().ravel()-t[rr]).max(),
                            np.abs(md.numpy().ravel()-u[rr]).max()])
    print('True and broken paired panels preserve sign-wise ranks, labels, all rows.')
    print('Matched full derivative against independent autograd, max abs T, pressure',np.max(rel,0))
    assert np.max(rel)<2e-5


def evaluate(c,w):
    z,_,_,_=c.forward(w)
    m,t,d,l=c.geometry(z)
    predicted=z.argmax(2)
    acc=(predicted==c.win).mean(0)
    loss=np.logaddexp(0,np.logaddexp(-m,-m/2-l)).mean()
    s=((m>0)&(m/2+l>0)).all(0)
    pair=(m>0).all(0)
    flips=((m[::2]+m[1::2])>0).all(0)
    s,acc,t,d,pair,flips=(v.reshape(3,2,2,-1) for v in (s,acc,t,d,pair,flips))
    def both(x):
        return x[2,:,0].mean(),x[2,:,1].mean()
    return np.array([s.mean(),acc.mean(),(predicted==c.alt).mean(),(predicted==c.A).mean(),
        loss,t.mean(),d.mean(),s[0].mean(),s[1:].mean(),*both(s),s[2].all(1).mean(),
        *both(t),*both(d),*both(acc),acc[0].mean(),acc[1:].mean(),pair[2].all(1).mean(),*both(flips)])


def branch(state,y,h,norm,k,sign):
    z,log=evolve(state,FORK,y,[END],rows=h,pulse=design(k),target=MODE[k],
                 dose=norm*(.5 if sign=='+' else -.5))
    match=abs(log[:,5:7]/(.5*norm[:,None])**2-1).max(0)
    stats=np.r_[match,log[:,4].sum(),abs(log[:,8:10]).max(0),log[:,7].sum()]
    assert max(match)<1e-4
    if k!='H':
        assert stats[3:5].max()<1e-4
    return z[0],stats


def scenario(fork,d,mask=None,stream=None,*,repeat=None):
    forecast=stream is None
    if repeat is None:
        data=angular(1783010,FORK,4) if forecast else stream[:FORK]
    else:
        assert forecast and mask is not None
        data=repeat
    unedited,log=evolve(fork,FORK,data,[END])
    if mask is None:
        assert forecast
        c=Cube(panel(1785100,2048),'P')
        t,_,_=c.lin(unedited[0,0])
        mask=np.argsort(-t,kind='stable')[:d//4]
    weights=[unedited[0]]
    diagnostics=[]
    for k,sign in ARMS[1:]:
        state,z=branch(fork,data,mask,log[:,0],k,sign)
        weights.append(state)
        diagnostics.append(z)
    w=np.stack(weights)[:,0]
    if forecast:
        scores=np.stack([evaluate(strata(1785101,256),b) for b in w])
        ix=[FIELDS.index(name) for name in ('S','S16','acc','CE','T')]
        utility=scores[1:,ix]*[1,1,1,-1,1]
        return dict(state=fork,mask=mask.astype(np.int8),pred=w,predscore=scores,
                    choose=np.argmax(utility,0).astype(np.int8)+1)
    results=np.stack([[evaluate(strata(seed,256),b) for b in w] for seed in (1790400,1790401)])
    released=[]
    for s in weights:
        f,_=evolve(s,END,stream[FORK:],[LATE])
        released.append(f[0,0])
    future=np.stack([evaluate(strata(1790402,256),p) for p in released])
    return dict(actual=w,released=np.stack(released),observed=results,log=np.stack(diagnostics),future=future)


def trial(i,forecast=None,seed=None):
    if seed is None:
        seed=FIRST+i
    y=iid(seed+1000,FORK if forecast is None else LATE,'P')
    out={}
    for d,n in SIZES.items():
        if i>=n:
            continue
        q=str(d)+'_'
        if forecast is None:
            s,_=evolve(start(seed,d),0,y,[FORK])
            v=scenario(s[0],d)
        else:
            v=scenario(forecast[q+'state'],d,forecast[q+'mask'],y[FORK:])
        out.update({q+k:u for k,u in v.items()})
    return out


def run(kind,lo,hi):
    pred=load('predict') if kind=='test' else None
    for i in range(lo,hi):
        t=time.process_time()
        forecasts=None if pred is None else {k:v[i] for k,v in pred.items() if len(v)>i}
        row=trial(i,forecasts)
        np.savez(CACHE/f'{kind}{i}.npz',**row)
        print(kind,i,time.process_time()-t,digest(row)[:16],flush=True)


def merge(kind):
    rows={}
    for i in range(max(SIZES.values())):
        with np.load(CACHE/f'{kind}{i}.npz') as f:
            for k,v in f.items():
                rows.setdefault(k,[]).append(v)
    result={k:np.stack(v) for k,v in rows.items()}
    for k,v in result.items():
        assert len(v)==SIZES[int(k.split('_')[0])] and np.isfinite(v).all()
    np.savez_compressed(ROOT/(kind+'.npz'),**result)
    print(kind,digest(result),len(result))


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    action=sys.argv[1]
    if action=='check':
        check()
    elif action=='pilot':
        for i in (0,SIZES[16]):
            t=time.process_time()
            pre=trial(i,seed=1651000)
            now=time.process_time()
            out=trial(i,pre,seed=1651000)
            print(i,'archive-key timing',now-t,time.process_time()-now,
                  len(pre),len(out),digest(out),flush=True)
            if i==0:
                np.savez(CACHE/'pairpilot.npz',**pre,**out)
    elif action=='merge':
        merge(sys.argv[2])
    elif action=='replay':
        p=trial(0)
        q=trial(0,p)
        for name,row in [('predict',p),('test',q)]:
            a=load(name)
            for k,v in row.items():
                np.testing.assert_array_equal(a[k][0],v)
            print('replay',name,0,digest(row))
    else:
        run(action,*map(int,sys.argv[2:]))
