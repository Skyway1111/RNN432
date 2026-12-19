"""Generate all numeric forecasts without reading any reference accuracy."""
import sys
import time
import closure
import flow
import line
import points
import refine
import warning
from study import *
from pick import mode

def metrics(w,k,g,n):
    full=closure.solve(w,g,int(CAPS[k]),record=True)
    y,c,z=full
    h=int(c[1])
    assert n==h
    scores=[];profiles=[z[:h]]
    for kind in range(1,4):
        val,paid,data=closure.solve(w,g[:h],closure.FULL,record=True,kind=kind)
        scores.append((val,int(paid[0])))
        assert paid[1]==h
        profiles.append(data)
    a,cost,obs=points.apply(w.astype('f'),points.grid(k),True)
    profiles.append(obs[:h])
    return np.array(scores),digest(profiles=np.stack(profiles),c=c,y=y),profiles

def legacy(w,k):
    cap=int(CAPS[k]);g=line.geometry(k);p=line.schedule(k)
    y,c,_=line.solve(w,g,p,cap,trace=True)
    a,t,_=flow.eval_set(w,*flow.geometry(flow.multiplicity(cap)),cap)
    return y,c,a,t

def forecast(group,dev=0,where=OUT):
    t=time.process_time()
    w=panel(group,bool(dev))
    if dev:w=w[:dev]
    fp=w.astype('f');m=len(w)
    ds=min(partial(group),m)
    x=np.empty((m,9,len(METHODS),2))
    counts=np.empty((m,9,len(closure.TAGS)),np.int32)
    parent=np.empty((m,9,12),np.int32)
    old=np.empty((m,9,10),np.int32)
    rstats=np.empty((m,9,6),np.int64)
    ablate=np.empty((m,len(DIAG_K),3,2))
    high=np.empty((m,2))
    layouts=np.empty((ds,9,4,2))
    verification=np.empty((m,len(DIAG_K)),'U64')
    plans=[];choices=[]
    for k,B in enumerate(CAPS):
        cap=int(B)
        g=closure.geometry(k)
        for i,v in enumerate(w):
            y,c,_=closure.solve(v,g,cap,trace=True)
            x[i,k,0]=y,c[0];counts[i,k]=c
            a,b,stats=refine.solve(unpack(v),cap)
            x[i,k,3]=a,b;rstats[i,k]=stats[:6]
            if k in DIAG_K:
                d=DIAG_K.index(k)
                alt,signature,values=metrics(v,k,g,c[1])
                ablate[i,d]=alt;verification[i,d]=signature
                del values
        u,p,a,t0=legacy(w,k)
        x[:,k,1]=np.column_stack([u,p[:,0]]);parent[:,k]=p
        x[:,k,2]=np.column_stack([a,t0[:,0]]);old[:,k]=t0
        for mult,offset in ((1,4),(2,6)):
            st=points.grid(k,mult);lat=points.lattice(k,mult)
            x[:,k,offset]=np.column_stack([[points.apply(v,st) for v in fp],np.full(m,st[2])])
            x[:,k,offset+1]=np.column_stack([[points.evaluate_lattice(v,lat) for v in fp],np.full(m,lat[2])])
        for j in range(4):
            variant=closure.native(k,2407200+j,mode(k))
            for i,v in enumerate(w[:ds]):
                y,c,_=closure.solve(v,variant,cap)
                layouts[i,k,j]=y,c[0]
        if k==8:
            other=line.schedule(k);other[13]=2.
            yh,ch,_=line.solve(w,line.geometry(k),other,cap)
            high[:]=np.column_stack([yh,ch[:,0]])
            for i,v in enumerate(w[:ds]):
                data=warning.select(v,[2400360 if dev else 2415000,group,i])
                d,pv,q,r,weights,mask,nums,base,c=data
                assert abs(base-u[i])<1e-10
                plans.append(digest(mask=mask,nums=nums,hits=d['hit'],weight=weights))
                choices.append(nums)
        assert np.all((x[:,k,:,0]>=0.)&(x[:,k,:,0]<=1.00001))
        assert np.all((x[:,k,:6,1]<=B)&(x[:,k,:6,1]>0))
        assert np.all(x[:,k,6:,1]<=2*B)
        print('forecast',group,k,'CPU',round(time.process_time()-t,2),flush=True)
    data=dict(W=np.array([sha(z) for z in w]),model=x,sweep=counts,line=parent,flow=old,
              rank=rstats,ablate=ablate,probe=high,profile=verification,layouts=layouts,
              policy=np.stack(choices),plans=np.array(plans))
    save(where/f'forecast{group}.npz',**data)
    print('SEALED',group,m,digest(**data),flush=True)

if __name__=='__main__':
    dev=int(sys.argv[1])
    for g in map(int,sys.argv[2:]):forecast(g,dev)
