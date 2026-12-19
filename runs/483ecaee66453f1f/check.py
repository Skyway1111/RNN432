"""Independent checks, replay and numerical accuracy. No model-selection code."""
from fractions import Fraction
import sys

import numpy as np

from geometry import changes,regions,summary,support
from model import (A,B,C,D,E,J,K,L,ROOT,WORK,T0,WARM,from_flat,lib,matched,moments,native,
                   pulse,rng,variant)
from record import balance,events,eta
from study import collect,digest,entry,init,load
from trial import PAIR,POS


def exact(w,p):
    # Solve every open polyhedral cone by intersection, without sorting cuts.
    a,b,c,k,l,j,d,e=map(lambda u:Fraction(float(u)),w)
    result=0
    for x in (-1,1):
        r=max(a*x,0)
        s=max(b*x,0)
        one=l*r+j*s
        two=c*r+k*s
        for mask in range(4):
            u,v=int(mask&1!=0),int(mask&2!=0)
            for z in (-1,1):
                lo,hi=-np.inf,np.inf
                for slope,intercept,sign in [(a,one,2*u-1),(b,two,2*v-1),
                    (a*d*u+b*e*v,one*d*u+two*e*v,z*p)]:
                    if sign*slope>0:
                        lo=max(lo,-intercept/slope)
                    elif sign*slope<0:
                        hi=min(hi,-intercept/slope)
                    elif sign*intercept<=0 and (intercept!=0 or sign>0 or (slope,intercept)==(a*d*u+b*e*v,one*d*u+two*e*v)):
                        hi=lo
                        break
                if lo<hi:
                    result|=2 if z>0 else 1
    return result


def torch_step(s,xy,t,mask=0,coefficient=None,site=-1,add=0.):
    import torch
    w=torch.from_numpy(s[0].copy()).requires_grad_()
    a,b,c,k,l,j,d,e=w
    x,y=torch.from_numpy(xy)
    r=(a*x).relu()
    q=(b*x).relu()
    local=(l*(r.detach() if mask else r)+j*q+(a.detach() if mask else a)*y).relu()
    if coefficient is not None:
        term=c*r.detach()+coefficient*(r-r.detach())
    else:
        term=c*r
    z=d*local+e*(term+k*q+b*y).relu()
    torch.nn.functional.binary_cross_entropy_with_logits(z,(y<x).double()).backward()
    g=w.grad.numpy()
    g[site]+=add
    lr=eta(t)
    mu=.9*s[1]+.1*g
    sq=.999*s[2]+.001*g**2
    move=mu/(1-.9**(t+1))/(np.sqrt(sq/(1-.999**(t+1)))+1e-8)
    move[D:]*=2
    return np.array([(1-.001*lr)*s[0]-lr*move,mu,sq]),g


def kernel_check(screen,trial):
    import torch
    from az.zoo import initialize,snapshot,training,update
    torch.set_num_threads(1)
    print('Torch',torch.__version__,'numpy',np.__version__)
    ix=np.flatnonzero(screen['take'])[:2]
    init_error=step_error=control_error=0.
    count=0
    for row in ix:
        seed=int(screen['seed'][row])
        model=training(initialize(seed,(2,2)).double())
        s=from_flat(screen['start'][row])
        xy=rng(seed,0).standard_normal((128,2,1024))
        path=variant(s,0,xy)[0]
        for t,batch in enumerate(xy):
            u=torch.from_numpy(batch.T)
            update(model,u,(u[:,1]<u[:,0]).long())
            target=from_flat(snapshot(model))
            init_error=max(init_error,np.max(abs(path[t+1]-target)))
        assert np.array_equal(path,native(s,0,128,rng(seed,0),True))
        f=screen['info'][row]
        t=int(f[0])
        w=screen['z'][row]
        xy=rng(seed,101).standard_normal((512,2,1024))
        ref=variant(w,t,xy)[0]
        assert np.array_equal(ref,pulse(w,t,xy,0.,0)[0])
        assert np.array_equal(ref,native(w,t,t+512,rng(seed,101),True))
        assert np.array_equal(variant(w,t,xy,4)[0][:9],ref[:9])
        for q in (w,trial['snapshots'][count,0,1]):
            for dose in (0.,f[3]):
                state=q.copy()
                state[0,A]-=dose
                z=state.copy()
                z[0,C]+=.1
                for mode in (0,1,4,5,6):
                    tape=np.full(128,z[0,C])
                    predicted,_=pulse(state,t,xy[:1],0.,0 if not mode else 128,mode,tape)
                    expected,_=torch_step(state,xy[0],t,mode!=0,tape[0] if mode==4 else None,
                                          L if mode==5 else K,tape[0] if mode in (5,6) else 0.)
                    step_error=max(step_error,np.max(abs(predicted[-1]-expected)))
        pair=np.array([w,ref[int(f[2])]])
        times=np.array([t,t+int(f[2])])
        for mode in (0,1,-1,2,-2):
            paths,doses=matched(pair,times,xy,f[3],mode=mode)
            for arm in (0,1):
                for u in (0,1,4,15,64,127):
                    state=paths[arm,u]
                    g=torch_step(state,xy[u],times[arm]+u)[1]
                    got=(paths[arm,u+1,1]-.9*state[1])/.1
                    # A/B/K edits only. Readout in compressed state is one row.
                    control_error=max(control_error,abs(np.linalg.norm(got-g)-doses[u]))
        assert np.array_equal(matched([w,w],[t,t],xy,f[3])[0][0],pulse(w,t,xy,f[3])[0])
        count+=1
    print('CPU Torch max errors 128 prefix, edits, matched norm',init_error,step_error,control_error)
    assert init_error<1e-11 and step_error<1e-11 and control_error<1e-11


def numeric_check(screen,trial):
    ix=np.flatnonzero(screen['take'])[:2]
    cases=[]
    for i,row in enumerate(ix):
        cases.extend((screen['z'][row],trial['snapshots'][i,0,1]))
    d=np.array(cases)
    means,_,squares=moments(d[:,0],True)
    approx,_,coarse=moments(d[:,0])
    print('Polar relative error, coarse vs refined mean/square',
          np.linalg.norm(means-approx)/np.linalg.norm(means),np.linalg.norm(squares-coarse)/np.linalg.norm(squares))
    # Draw true batches while holding weights fixed by restoring the start each call.
    err=[]
    for i,s in enumerate(d):
        xy=rng(int(screen['seed'][ix[0]]),111+i).standard_normal((1024,2,1024))
        state=s.copy()
        state[1:]=0
        g=np.array([10*variant(state,10000,b[None])[0][1,1] for b in xy])
        scale=np.sqrt(np.maximum(squares[i]-means[i,:8]**2,0))
        use=scale>1e-6
        z=(g.mean(0)-means[i,:8])[use]/scale[use]*np.sqrt(len(g))
        ratio=g.std(0)[use]/scale[use]
        noise=rng(int(screen['seed'][ix[0]]),121+i).standard_normal((4096,24))
        _,draw,_=moments(np.tile(s[0],(len(noise),1)),True,noise)
        denom=np.linalg.norm(np.cov(g[:,use].T))
        gap=np.linalg.norm(np.cov(g[:,use].T)-np.cov(draw[:,:8][:,use].T))/denom
        err.extend(z)
        print('MC-polar',i,'scaled errors',z.round(3),'sd ratio',ratio.round(3),'cov rel',round(gap,4))
    assert np.max(np.abs(err))<6


def geometry_check(screen,trial):
    # Dense direct logits only audit angular masses. Support is checked separately.
    grid=(np.arange(65536)+.12345)*(2*np.pi/65536)
    x,y=np.cos(grid),np.sin(grid)
    mx=0
    for i in range(min(len(trial['seed']),4)):
        j=int(np.searchsorted(screen['seed'],trial['seed'][i]))
        p=int(screen['p'][j])
        for w in trial['pw'][i,0].reshape(-1,8):
            a,b,c,k,l,h,d,e=w
            v=np.maximum(0,a*x)
            u=np.maximum(0,b*x)
            raw=p*(d*np.maximum(0,l*v+h*u+a*y)+e*np.maximum(0,c*v+k*u+b*y))
            lab=p*(y-x)<0
            reg=regions(w,p)
            out=summary(reg)
            assert exact(w,p)==out[-1]
            direct=[((raw>0)==lab).mean(),((raw>=0)==lab).mean(),(raw==0).mean()]
            mx=max(mx,np.max(abs(out[[1,2,4]]-direct)))
        for v,u in trial['pw'][i,0].transpose(1,0,2):
            r,s=regions(v,p),regions(u,p)
            ch=changes(r,s)
            np.testing.assert_allclose(ch[[4,7]]-ch[[5,8]],summary(s)[1:3]-summary(r)[1:3],atol=2e-14)
    print('Grid mass max error',mx)
    assert mx<.0002


def verify(pilot,full):
    root=WORK if pilot else ROOT
    screen=load(root/'screen.npz')
    trial=load(root/'trial.npz')
    kernel_check(screen,trial)
    numeric_check(screen,trial)
    geometry_check(screen,trial)
    if not full:
        return
    take=np.flatnonzero(screen['take'])
    nlate=int(np.sum(trial['late'].any(axis=(1,2,3))))
    print('late cohort',nlate)
    for file in ('screen','forecast','blindpred','trial','blind'):
        d=load(root/(file+'.npz'))
        print(file,len(d['seed']),digest(d))
    for i in sorted(set([0,1,len(take)-1])):
        row=take[i]
        seed=screen['seed'][row]
        item=entry((int(seed),init(seed)))
        for k in item:
            assert np.array_equal(item[k],screen[k][row]),(k,i)
        for name in ('forecast','trial'):
            actual=load(root/(name+'.npz'))
            one=collect(name,screen,i,i+1,nlate)
            for k,v in one.items():
                assert np.array_equal(v[0],actual[k][i]),(name,i,k)
        print('Replay exact',seed)
    for name in ('blindpred','blind'):
        actual=load(root/(name+'.npz'))
        out=collect(name,screen,0,2,nlate)
        for k,v in out.items():
            assert np.array_equal(v,actual[k][:2]),(name,k)
    print('Replay exact blind',actual['seed'][:2])


if __name__=='__main__':
    verify('--pilot' in sys.argv,'--full' in sys.argv)
