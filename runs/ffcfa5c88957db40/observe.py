"""Paired assignments, independent futures, surgical controls and complete outcomes."""
from itertools import combinations
from time import thread_time
import numpy as np
from engine import draw,evolve,pairs
from experiment import N,H,ARMS,CORE,LOCAL_N,PANELS,stream,table


def compare(w,pair):
    return table(pairs(w[0],w[1]),pair)


def local(p,i,t,dev):
    state=p['state']
    results=[];paths=[]; dose=[]
    for j in range(LOCAL_N):
        x=draw(stream(2225000,i,t,j,1,dev),1,2)
        coin=stream(2224000,i,t,j,1,dev).choice([-1,1])
        branches=evolve(state,t,x,coin*np.stack([-p['local'],p['local']])[:,:,None,:])
        # Exact empirical equality of each parameter AND its two moments.
        assert np.all(np.sort(branches,axis=0)==np.sort(branches[:,:1],axis=0))
        w=branches[...,0,:]
        dose.append(np.linalg.norm(w[1,0]-w[0,0]))
        z=compare(w,i%3)
        z[:,[0,5,7]]*=coin
        results.append(z)
        if j==0:
            tail=stream(2225000,i,t,j,2,dev)
            u=1
            for stop in (16,64,160):
                branches=evolve(branches,t+u,draw(tail,stop-u))
                z=compare(branches[...,0,:],i%3)
                z[:,[0,5,7]]*=coin
                paths.append(z)
                u=stop
    return np.array(results),np.array(paths),np.array(dose)


def surgery(w,p,pair,r):
    """At release+32 exchange one final weight. Also equalize pair radii."""
    left,right=w[:,1]
    diff=right-left
    j=p['edges'][r,0]
    pool=np.arange(4,20) if j<20 else np.arange(20,32)
    pool=pool[pool!=j]
    sham=pool[abs(abs(diff[pool])-abs(diff[j])).argmin()]
    large=4+abs(diff[4:]).argmax()
    naive=4+abs(p['current'][4:]).argmax()
    ix=np.r_[p['edges'][r],sham,large,naive]
    v=np.broadcast_to(left,(len(ix),32)).copy()
    v[np.arange(len(ix)),ix]=right[ix]
    change=table(pairs(left,v),pair)
    pred=p['target'][ix]*p['delta'][r,ix]
    effects=np.column_stack([ix,pred,change[:,0],change[:,1],change[:,2],diff[ix],p['delta'][r,ix]])
    # Match A to each rival at the smaller actual distance, preserving both midpoints.
    other=np.array([0,2,3,4])
    norm=np.linalg.norm(w[1]-w[0],axis=-1)
    radius=np.minimum(norm[1],norm[other])
    idx=np.stack([np.full_like(other,1),other])
    mid=w[:,idx].mean(0)
    offset=(w[1,idx]-w[0,idx])*.5*(radius/norm[idx].clip(min=1e-30))[:,:,None]
    return effects,table(pairs(mid-offset,mid+offset),pair)


def observe(p,i,t,dev=False):
    start=thread_time()
    first,paths,dose=local(p,i,t,dev)
    timing=[thread_time()-start]
    pair=i%3
    core=[]; end=[]; post=[]; long=[]; edge=[]; eq=[]; distances=[]; ww=[]; mw=[]
    for r in range(PANELS):
        k=len(CORE) if r else len(ARMS)
        coin=p['coins'][r]
        code=p['rules'][:k]*coin[:,None]
        route=np.concatenate([-code,code,np.full((1,N,32),3,np.int8)])
        x=draw(stream(2226000,i,t,r,0,dev),N,2)
        branches=evolve(p['state'],t,x,route)
        w=branches[:-1,0].reshape(2,k,32)
        end.append(compare(w[:,:len(CORE)],pair))
        rng=stream(2226000,i,t,r,1,dev)
        branches=evolve(branches,t+N,draw(rng,H))
        w=branches[:-1,0].reshape(2,k,32)
        z=compare(w,pair)
        if not r:
            allpost=z
            allstates=branches[:-1].reshape(2,k,3,32)
        core.append(z[:len(CORE)])
        dist=w[1]-w[0]
        distances.append(np.linalg.norm(dist[:len(CORE)],axis=1))
        a,b=surgery(w,p,pair,r)
        edge.append(a);eq.append(b)
        ww.append(np.concatenate([w[:,:len(CORE)],np.broadcast_to(branches[-1,0],(2,1,32))],axis=1))
        mw.append(np.linalg.norm((w[1,1]+w[0,1])*.5-p['w']))
        # The two branches in each pair receive the same ordinary tail.
        stop=256
        q=branches[:-1].reshape(2,k,3,32)[:,:4]
        q=evolve(q,t+N+H,draw(rng,stop-H))
        post.append(compare(q[...,0,:],pair))
        if not r:
            q=q[:,:2]
            for u in range(256,1024,128):
                q=evolve(q,t+N+u,draw(rng,128))
            long=compare(q[...,0,:],pair)
    timing.append(thread_time()-start-sum(timing))
    # All independent cross-panel comparisons, averaged over the two complementary orientations.
    a,b=zip(*[(ww[r][j],ww[s][k]) for r,s in combinations(range(PANELS),2)
              for j in range(2) for k in range(2)])
    indep=table(pairs(np.stack(a),np.stack(b)),pair).mean(0)
    timing.append(thread_time()-start-sum(timing))
    return dict(first=first,paths=paths,dose=dose,paired=np.array(core),allpost=allpost,end=np.array(end),
                later=np.array(post),last=long,edge=np.array(edge),equal=np.array(eq),indep=indep,
                distance=np.array(distances),error=np.array(mw),timing=np.array(timing),weights=np.array(ww),
                allstates=allstates)
