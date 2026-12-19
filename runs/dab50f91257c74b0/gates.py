"""Post hoc frozen-mask interventions beyond the first accepted winner; no estimates."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr,ndtri

from attribution import acceptance
from common import CAPS,ROOT,STREAM,dev,read,weights,write,sha
from direct import classify
from forecast import rays
from high import forecast
from scores import boot,mean,ratio,report

GROUPS=((1,7),(1,3),(4,3),(6,3))
STRATA=8


def last(w,x):
    h=x[:,0,None]*w.Wi
    for u in x.T[1:]:
        h=np.maximum(0.,h)@w.Wh.T+u[:,None]*w.Wi
    return h


def velocity(w,x,p,q):
    """Last preactivation and exact two-input response holding earlier gate masks fixed."""
    h=np.zeros((len(x),16))
    j=np.zeros((len(x),2,16))
    for t,u in enumerate(x.T):
        z=h@w.Wh.T+u[:,None]*w.Wi
        j=(j.reshape(-1,16)@w.Wh.T).reshape(-1,2,16)
        j[t==p,0]+=w.Wi
        j[t==q,1]+=w.Wi
        if t<9:
            j*=z[:,None,:]>0
            h=np.maximum(0.,z)
    return z,j


def inspect(w,orient,g,b,i,test=False):
    won,v,knot,a,p,q=acceptance(w,orient,b)
    f,_,_,_,r=rays(int(CAPS[b]))
    n=len(p)
    row=np.nonzero(won)[0]
    x=a[row].copy()
    h=np.arange(len(row))
    p,q,r=p[row],q[row],r[row]
    k=knot[row]
    checked=k>0
    top=np.stack([p,q],axis=1)
    sf=ndtr(-x[h[:,None],top])
    x[checked,p[checked]]=f[row[checked]//2,14+k[checked]]
    x[checked,q[checked]]=f[row[checked]//2,17+k[checked]]
    z,deriv=velocity(w,x,p,q)
    np.testing.assert_array_equal((np.maximum(z,0.)@w.Wo.T).argmax(1),q)
    upper=f[row//2,13].astype(int)
    group=2*k+(p==9)+8*upper
    prob=v[row]
    answer=np.zeros((2,16,16))
    rival=np.zeros((2,16,3))
    for half in range(2):
        rng=STREAM([2258020 if test else 2248020,g,b,i,half])
        for left in range(0,len(x),512):
            sl=slice(left,left+512)
            m=len(x[sl])
            sub=np.arange(m)
            u=prob[sl,None]*(np.arange(STRATA)+rng.random((m,STRATA)))/STRATA
            y=x[sl].repeat(STRATA,axis=0)
            flow=np.broadcast_to(z[sl,None,:],(m,STRATA,16)).copy()
            for j,slot in enumerate((p[sl],q[sl])):
                value=-ndtri(sf[sl,j,None]*u**((2-j)/3))
                y[np.arange(len(y)),slot.repeat(STRATA)]=value.ravel()
                dx=value-x[sl][sub,slot,None]
                flow+=deriv[sl,j,None,:]*dx[:,:,None]
            moved=last(w,y)
            held=flow.reshape(-1,16)
            mask=(z[sl]>0).repeat(STRATA,axis=0)
            def choose(t):
                return (t@w.Wo.T).argmax(1)
            native=choose(np.maximum(0.,moved))
            frozen=choose(mask*held)
            last_only=choose(np.maximum(0.,held))
            before_only=choose(mask*moved)
            target=q[sl].repeat(STRATA)
            if test:
                actual,lab,_,_=classify(w.flat(),np.ascontiguousarray(y.T))
                np.testing.assert_array_equal(actual,native)
                np.testing.assert_array_equal(lab,target)
                h0=np.zeros((m,16))
                live=h0.repeat(STRATA,axis=0)
                for l in range(10):
                    c=h0@w.Wh.T+x[sl,l,None]*w.Wi
                    d=live@w.Wh.T+y[:,l,None]*w.Wi
                    h0=np.maximum(c,0.)
                    live=d*(c>0).repeat(STRATA,axis=0)
                np.testing.assert_allclose(d,held,atol=5e-10,rtol=1e-10)
            code=(native!=target)*8+(frozen!=target)*4+(last_only!=target)*2+(before_only!=target)
            key=group[sl].repeat(STRATA)
            mass=prob[sl].repeat(STRATA)/(n*STRATA)
            answer[half]+=np.bincount(16*key+code,weights=mass,minlength=256).reshape(16,16)
            to=np.where(native==p[sl].repeat(STRATA),0,np.where(native==r[sl].repeat(STRATA),1,2))
            rival[half]+=np.bincount(3*key+to,weights=mass*(native!=target),minlength=48).reshape(16,3)
    np.testing.assert_allclose(answer.sum((1,2)),prob.sum()/n)
    np.testing.assert_allclose(answer[:,:,8:].sum(2),rival.sum(2))
    return answer,rival


def run(test):
    if test:
        w=dev()
        pred,_=forecast(w)
        a,_=inspect(w,pred,1,7,0,True)
        print("development mask/Jacobian checks passed",a.shape,"CPU",process_time())
        return
    frozen=read(ROOT/"high.npz")
    for g,b in GROUPS:
        rows=[]
        pred=read(ROOT/f"pred{g:02}.npz")
        for i in range(192):
            w=weights(g,i)
            if b==7:
                orient,_=forecast(w)
                assert sha(orient)==frozen["hashes"][i]
            else:
                orient=pred["orient"][i]
            rows.append(inspect(w,orient,g,b,i))
            if i%32==31:
                print("gates",g,b,i+1,process_time(),flush=True)
        joint,rival=map(np.stack,zip(*rows))
        write(ROOT/f"gates{g:02}{b}.npz",joint=joint,rival=rival)


def score():
    print("\nPost hoc masks after acceptance. Raw misses disappearing under all-frozen masks, false losses, joint restoration.")
    thirds={}
    for g,b in GROUPS:
        z=read(ROOT/f"gates{g:02}{b}.npz")
        events=z["joint"].mean(1)
        rival=z["rival"].mean(1)
        role=np.arange(16)%8
        for checked in (False,True):
            for last_max in (False,True):
                use=(role>=2)==checked
                if last_max:
                    use&=role%2==1
                a=events[:,use].sum(1)
                miss=a[:,8:].sum(1)
                disappear=a[:,8:12].sum(1)
                false=a[:,4:8].sum(1)
                local=a[:,10:12].sum(1)
                remote=a[:,[9,11]].sum(1)
                final_only=a[:,[10,11,14,15]].sum(1)
                prev_only=a[:,[9,11,13,15]].sum(1)
                rivals=rival[:,use].sum(1)
                if b==3 and not checked and last_max:
                    thirds[g]=(rivals[:,1],miss)
                print(g,b,"checked" if checked else "safe","last M" if last_max else "all",
                      "miss mass",mean(miss),"vanish",ratio(disappear,miss),
                      "frozen false-loss / miss",ratio(false,miss),
                      "last-live / vanished",ratio(local,disappear),"early-live / vanished",ratio(remote,disappear),
                      "last-live / miss",ratio(final_only,miss),"early-live / miss",ratio(prev_only,miss),
                      "to M T other",*(ratio(v,miss) for v in rivals.T))
    def frac(g,w):
        a,d=thirds[g]
        return (w@a)/(w@d)
    for g in (4,6):
        print("Safe M last, third wins conditional on native loss. Final minus group",g,
              report(frac(1,np.ones(192))-frac(g,np.ones(192)),frac(1,boot(192))-frac(g,boot(192))))


if __name__=="__main__":
    if sys.argv[1]=="score":
        score()
    else:
        run(sys.argv[1]=="dev")
