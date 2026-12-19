"""Forecast only from a saved cut. No future minibatches are read or simulated."""
import argparse
import time

import numpy as np

from common import (AGE, ARMS, BIAS, CACHE, CHECK, CORE, HERE, NAMES, SIG, decode, eligible,
                    encode, geometry, rate)
from law import FACTOR, error, field, mv, outer, recenter, transpose

ORDINARY=['N','F','L','Q','H']
CROSS=['M','P','MPair','PPair','FM','FP','LM','LP']
MODES={'full':CORE,'independent':CROSS,
       **{m:ORDINARY+CROSS[:4] for m in ['flat','nohessian','noslope','nofeedback','frozen','flow']}}


def forecast(state, cfg, mode='full', block=64,nr=10,nv=32,path=None,diagnostics=None):
    x0,m,v,mu,perm=decode(state)
    k,beta,beta2=cfg.T
    k=k.astype(np.int32)
    prod=np.full(len(x0),.999**AGE)
    rates=rate(AGE+np.arange(CHECK[-1]))
    D0=FACTOR/(np.sqrt(v/(1-prod[:,None]))+1.e-8)
    x=recenter(x0,D0)
    initial=x.copy()
    first_v=v.copy()
    bad=~eligible(x)
    old=np.zeros((len(x),2,2))
    t=0
    decay=1.
    out=[]
    worst=np.zeros(len(x))
    peak=np.zeros(len(x))
    # Forecast error, c deviations, centered variances/cross/lag1/lag2, and stiffness.
    for target in CHECK:
        moments=np.zeros((len(x),14))
        origin=t
        while t<target:
            step=min(int(target)-t,block,16 if t<64 else block)
            eta=np.full(len(x),rates[t:t+step].mean())
            D=D0 if mode=='frozen' else FACTOR/(np.sqrt(v/(1-prod[:,None]))+1.e-8)
            x[bad]=initial[bad]
            D[bad]=D0[bad]
            f,q,center,C,dual,J,invalid,d,res=field(x,D,eta,beta,k,old,mode,nr,nv)
            if diagnostics is not None:
                diagnostics.append((step,geometry(x)[0],center.copy(),C.copy(),dual.copy()))
            if path is not None:
                # For the scalar tie simulator only. Remove the equilibrium normal force.
                base=f-mv(transpose(J),center/(8*np.sqrt(np.pi)*geometry(x)[0]))
                path.append(np.column_stack([np.full(len(x),step),x,base,v,J.reshape(len(J),-1)]))
            old=C[:,0]
            worst=np.maximum(worst,res)
            peak=np.maximum(peak,d[:,1]*(1-beta)/(2*(1+beta)))
            bad|=invalid|~np.isfinite(f+q).all(1)
            if bad.any():
                f[bad]=m[bad]
                old[bad]=0.
                q[bad]=first_v[bad]
                center[bad]=0.
                C[bad]=0.
            S=geometry(x)[0]
            offset=center/S
            scaled=C/S[:,None,None,:]**2
            z=scaled+outer(offset,offset)[:,None]
            moments+=step*np.column_stack([error(offset,scaled[:,0]),offset,
                       z[:,0,0,0],z[:,0,1,1],z[:,0,0,1],z[:,1,0,0],z[:,1,1,1],
                       z[:,2,0,0],z[:,2,1,1],d,scaled[:,0,0,0],scaled[:,0,1,1]])
            retain=beta**step
            avg=(beta*(1-retain)/((1-beta)*step))[:,None]
            drift=D*((1-avg)*f+avg*m)+.001*x
            drift-=D*mv(transpose(J),mv(dual,drift/D))
            x=x-step*eta[:,None]*drift
            m=retain[:,None]*m+(1-retain[:,None])*f
            decay*=np.prod(1-.001*rates[t:t+step])
            hold=beta2**step
            v=hold[:,None]*v+(1-hold[:,None])*q
            prod*=hold
            t+=step
            bad|=(x[:,:4]<=0).any(1)|~np.isfinite(x).all(1)
            x[bad]=initial[bad]
            x=recenter(x,D)
            bad|=~eligible(x)|~np.isfinite(x).all(1)
        moments/=target-origin
        a=moments[:,1:3]
        moments[:,3:10]-=np.column_stack([a*a,a[:,0]*a[:,1],a*a,a*a])
        pred=x+mv(transpose(dual),center)
        w=encode(pred,mu*decay,perm)
        if bad.any():
            w[bad]=state[bad,0]
            v[bad]=first_v[bad]
            moments[bad]=0.
            c=geometry(x0[bad])[1]
            moments[bad,0]=np.sum(abs(np.arctan(c)-np.arctan(SIG)),1)/(2*np.pi)
        out.append((w,v.copy(),moments,bad.copy(),peak.copy(),worst.copy()))
    return {name:np.stack(parts,1) for name,parts in zip(
            ['weights','v','model','failed','stiff','residual'],zip(*out))}


def bias_predictions(res,state,nr,nv):
    """Drive only the fast mean. Preserve both the D drift and local stochastic variance."""
    trace=[]
    d=forecast(state,np.tile(ARMS['D'],(len(state),1)),nr=nr,nv=nv,diagnostics=trace)
    assert len(state)>1
    assert not d['failed'].any()
    assert len(trace)==67
    _,_,_,_,perm=decode(state)
    factors=[]
    out={key:np.repeat(value[:,None],len(BIAS),axis=1) for key,value in d.items()}
    t=j=base=0
    for step,S,mu,C,dual in trace:
        kappa=1/(8*np.sqrt(np.pi)*S)
        law=kappa*mu
        approx=SIG*np.pi**2/(48*np.sqrt(np.pi)*S*S)
        mean=(law.sum(0)-law)/(len(law)-1)
        dose=np.stack([law,-law,approx,mean],1)
        factors.append(dose)
        move=-dose/kappa[:,None]
        offset=(mu[:,None]+move)/S[:,None]
        scaled=C[:,None]/S[:,None,None,None,:]**2
        z=scaled+outer(offset,offset)[:,:,None]
        model=out['model'][:,:,j]
        if t==base:
            model[:,:,:10]=0.
        model[:,:,:10]+=step*np.concatenate([error(offset,scaled[:,:,0])[...,None],offset,
                     z[:,:,0,0,0,None],z[:,:,0,1,1,None],z[:,:,0,0,1,None],
                     z[:,:,1,0,0,None],z[:,:,1,1,1,None],z[:,:,2,0,0,None],z[:,:,2,1,1,None]],2)
        t+=step
        if t==CHECK[j]:
            model[:,:,:10]/=t-base
            a=model[:,:,1:3]
            model[:,:,3:10]-=np.concatenate([a*a,a[:,:,:1]*a[:,:,1:],a*a,a*a],2)
            dx=move@dual
            out['weights'][:,:,j]+=encode(dx,np.zeros_like(move),perm[:,None])
            base=t
            j+=1
    res['bias']=np.ascontiguousarray(np.stack(factors,1))
    res['full_arms']=NAMES
    for key,value in out.items():
        name='full_'+key
        res[name]=np.concatenate([res[name],value],1)


def execute(folder,modes,count=None,block=64,nr=10,nv=32):
    pre=np.load(folder/'cut.npz')
    state=pre['state'][pre['ok']][:count]
    seeds=pre['seeds'][pre['ok']][:count]
    res={'seeds':seeds,'check':CHECK}
    for mode in modes:
        names=MODES[mode]
        rows=np.repeat(state,len(names),0)
        cfg=np.tile([ARMS[n] for n in names],(len(state),1))
        parts=[]
        begin=time.perf_counter()
        for start in range(0,len(rows),1024):
            parts.append(forecast(rows[start:start+1024],cfg[start:start+1024],mode,block,nr,nv))
        res[mode+'_arms']=names
        for key in parts[0]:
            val=np.concatenate([p[key] for p in parts])
            val=val.reshape((len(state),len(names))+val.shape[1:])
            if mode=='full' or key in ('failed','weights'):
                res[mode+'_'+key]=val
        print('predicted',mode,len(state),'x',len(names),'fallback',res[mode+'_failed'][:,:,-1].sum(0),
              'elapsed',round(time.perf_counter()-begin,3),flush=True)
    if "full" in modes:
        bias_predictions(res,state,nr,nv)
    return res


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    p.add_argument('--count',type=int)
    p.add_argument('--block',type=int,default=64)
    p.add_argument('--nr',type=int,default=10)
    p.add_argument('--nv',type=int,default=32)
    p.add_argument('--modes',nargs='+',default=list(MODES))
    p.add_argument('--file',default='forecast.npz')
    a=p.parse_args()
    folder=HERE if a.held else CACHE
    output=folder/a.file
    if a.held and (output.exists() or (folder/'future.npz').exists()):
        raise FileExistsError(output)
    res=execute(folder,a.modes,a.count,a.block,a.nr,a.nv)
    np.savez_compressed(output,**res)
