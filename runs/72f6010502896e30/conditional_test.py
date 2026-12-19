"""Independent rank integration, reversal mass and outer vs inner error."""
from time import process_time
import sys
from scipy.special import ndtr
from acquire import metrics
from rate import inputs
import closure
import line
import policy
import warning
from conditional import strata
from sweep import sweep
from study import *

RANK=('sweep',*DIAG,'points')
QCOL=('risk','cell','abs','mean','max','score')
LEGACY=('earlier','unchecked','checked','recovered')
def rank(w,a,i):
    k=8
    h=a['sweep'][i,k,1]
    g=closure.geometry(k)
    alt,sign,pred=metrics(w,k,g,h)
    assert sign==a['profile'][i,-1]
    np.testing.assert_array_equal(alt,a['ablate'][i,-1])
    g=g[:h]
    x=g[:,:10].astype(float)
    idx=g[:,10:13].astype(np.int32)
    y=sweep(unpack(w),x,idx,float(g[0,13]))
    assert np.all(y[:,3]>0)
    gold=y[:,:3]
    wt=g[:,15:18].astype(float)
    size=g[:,18:21].astype(float)
    mass=(wt*size).sum(1)
    norm=mass.sum()
    # Every line is matched, including the rows the capped solver actually completed.
    assert mass.min()>0 and size.min()>0
    est=np.stack(pred)
    delta=est-gold
    diff=(delta*wt).sum(2)/mass
    risk=(diff**2@mass)/norm
    cell=(delta**2*(wt/size)).sum((1,2))/norm
    avg=diff@mass/norm
    actual=(gold*wt).sum()/norm
    profile=np.array([risk,cell,abs(diff)@mass/norm,avg,np.max(abs(diff),axis=1),actual+avg]).T
    np.testing.assert_allclose(profile[0,-1],a['model'][i,8,0,0],atol=2e-7,rtol=0)
    np.testing.assert_allclose(profile[1:4,-1],alt[:,0],atol=2e-7,rtol=0)
    return profile,np.array([actual,norm,y[:,5].sum(),a['sweep'][i,k,2]])

def gap(w,a,i,seed,levels):
    k=8;rules=line.schedule(k)
    val,c,z=line.solve(w,line.geometry(k),rules,int(CAPS[k]),rays=True,trace=True)
    np.testing.assert_array_equal(c,a['line'][i,k])
    assert val==a['model'][i,k,1,0]
    g=line.geometry(k)[:c[1]]
    z=z[:2*len(g)]
    h,p,q,t=policy.axes(g)
    alpha=(2*g[h,p].astype(float)+g[h,q])/np.sqrt(5)
    j=np.where(z[:,1]>0,z[:,1]-1,rules[12]).astype(int)
    up=g[h,13].astype(int)
    d=np.where(j>0,rules[6*up+j-1],0.)
    assert np.array_equal(d>0,j>0)
    cut=ndtr(-alpha-np.sqrt(5)*g[h,26]*d)/ndtr(-alpha)
    true=strata(w,g,False,cut,seed,levels).astype(float)/levels
    wt=g[h,27].astype(float);wt/=wt.sum()
    center=true[:,0]@wt
    unchecked=true[:,1]@(wt*(j==0))
    checked=true[:,1]@(wt*(z[:,1]>1))
    recovered=-true[:,4]@(wt*(z[:,1]==0))
    earlier=val-center-unchecked-checked-recovered
    terms=np.column_stack([earlier,unchecked,checked,recovered])
    risk=((z[:,0]-true[0,0])*(z[:,0]-true[1,0]))@wt
    np.testing.assert_allclose(terms.sum(1),val-center,atol=1e-15)
    return np.r_[center,terms.ravel(),risk]

def test(g,dev):
    t=process_time()
    w,a=inputs(g,dev)
    captures=[];quant=[];evidence=[];old=[]
    lines=min(len(w),len(a['plans']))
    full=lines if g>=15 else min(24,lines)
    for i,v in enumerate(w):
        profile,data=rank(v,a,i)
        quant.append(profile);evidence.append(data)
        if i<lines:
            d=warning.select(v,[2400360 if dev else 2415000,g,i])
            z,p,q,r,wt,mask,nums,base,c=d
            key=digest(mask=mask,nums=nums,hits=z['hit'],weight=wt)
            assert key==a['plans'][i]
            np.testing.assert_array_equal(nums,a['policy'][i])
            out,_,_=warning.truth(v,d,[2400465 if dev else 2415001,g,i],8 if dev else 32)
            captures.append(out)
        if i<full:
            old.append(gap(v,a,i,[2400466 if dev else 2416000,g,i],4 if dev else 16))
    results=dict(rank=np.stack(quant),exact=np.stack(evidence),warn=np.stack(captures),gap=np.stack(old))
    save(OUT/f'cond{g}.npz',**results)
    print('conditional',g,len(w),lines,full,digest(**results),round(process_time()-t,1),flush=True)

if __name__=='__main__':
    for g in map(int,sys.argv[2:]):test(g,sys.argv[1]=='dev')
