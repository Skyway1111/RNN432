"""Stratified conditional checks. No grid or network decisions are fitted here."""
from time import process_time
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from common import OUT, STREAM, classify, digest, group, load, save, sha
from forecast import BIG, anchor, as_exponential, as_physical, config
import flow
import line
import policy

METHODS=('line','no_split','no_check','neither','flow')
PARTS=('pre','tie','checked','rescue')
PANELS=((3,False),(8,False),(8,True))


def reproduce(w,k,parent,expected):
    f,r=anchor(k)
    g=as_physical(f) if parent else line.geometry(k)
    e=f if parent else as_exponential(g)
    hashes=[]; estimates=[]; values=[]
    for j,name in enumerate(METHODS):
        if name=='flow':
            y,c,z=flow.eval_set(w,e,r,BIG,rays=True)
            hashes.append(digest(g=e,z=z,c=c,y=y))
            values.append(z)
            d,_=policy.detail(w,e,r,c)
            k1=d[:,0].astype(int)
            win1=d[:,2].astype(bool)
        else:
            y,c,z=line.solve(w,g,config(k,name),BIG,rays=True)
            hashes.append(digest(g=g,z=z,c=c,y=y))
            values.append(z[:,0])
            if j==0:
                win0=z[:,1]>0
                k0=np.where(win0,z[:,1]-1,line.schedule(k)[12]).astype(int)
        estimates.append(y)
    np.testing.assert_array_equal(hashes,expected)
    return g,np.array(estimates),np.stack(values),((k0,win0),(k1,win1))


def strata(w,g,old,cut,prefix,count):
    h,p,q,t=policy.axes(g)
    x=g[h,:10].astype(float)
    n=len(h)
    i=np.arange(n)
    m0,s0=x[i,p],x[i,q]
    z=(2*m0+s0)/np.sqrt(5)
    base=ndtr(-z)
    top,runner=ndtr(-m0),ndtr(-s0)
    total=np.zeros((2,5,n),np.uint16)
    # Both integration laws use the same survival probabilities within each half.
    for half in range(2):
        rng=STREAM([*prefix,half])
        for j in range(0,count,4):
            u=(rng.uniform(size=(4,n))+np.arange(j,j+4)[:,None])/count
            values=np.broadcast_to(x,(4,*x.shape)).copy()
            if old:
                e=np.cbrt(u)
                values[:,i,p]=-ndtri(top*e*e)
                values[:,i,q]=-ndtri(runner*e)
            else:
                a=(-ndtri(base*u)-z)/np.sqrt(5)
                values[:,i,p]=m0+2*a
                values[:,i,q]=s0+a
            hits=classify(w,values.reshape(-1,10).T.copy())
            win=hits[0].reshape(4,n)
            assert (hits[1].reshape(4,n)==q).all()
            after=u<cut
            total[half,0]+=(win==q).sum(0,dtype=np.uint16)
            total[half,1]+=(after&(win!=q)).sum(0,dtype=np.uint16)
            total[half,2]+=(after&(win==t)).sum(0,dtype=np.uint16)
            total[half,3]+=(after&(win==p)).sum(0,dtype=np.uint16)
            total[half,4]+=(after&(win==q)).sum(0,dtype=np.uint16)
    return total


def summarize(w,k,parent,expected,prefix,count):
    g,est,preds,stops=reproduce(w,k,parent,expected)
    h,p,q,t=policy.axes(g)
    s=g[h,13].astype(int)
    result={'pred':est}
    for old,(last,win) in enumerate(stops):
        if old:
            weight=np.ones(len(h))/len(h)
            sf=np.exp(-3*flow.rules()[s,last].astype(float))
            vec=preds[-1:]
        else:
            weight=g[h,27].astype(float)
            weight/=weight.sum()
            raw=line.schedule(k)
            d=np.where(last>0,raw[6*s+last-1],0.)
            a=g[h,:10].astype(float)
            ix=np.arange(len(h))
            z=(2*a[ix,p]+a[ix,q])/np.sqrt(5)
            sf=ndtr(-z-np.sqrt(5)*g[h,26]*d)/ndtr(-z)
            vec=preds[:-1]
        agg=vec@weight
        np.testing.assert_allclose(agg,est[-1:] if old else est[:-1],atol=1e-7,rtol=0)
        samples=strata(w,g,old,sf,prefix,count)
        result[f'hash{old}']=sha(samples)
        a=samples.astype(float)/count
        u=a[:,0]@weight
        losses=a[:,1]@(weight*win)
        safe=a[:,1]@(weight*(last==0)*win)
        # A stopped loss can still recover. Subtract the sampled successes on that tail.
        rescues=-a[:,4]@(weight*~win)
        tie=a[:,2:4]@(weight*win)
        residual=est[-1 if old else 0]-u-losses-rescues
        result[f'parts{old}']=np.column_stack([residual,safe,losses-safe,rescues])
        result[f'outer{old}']=u
        result[f'winners{old}']=np.column_stack([losses,tie])
        result[f'risk{old}']=((vec-a[0,0])*(vec-a[1,0]))@weight
    return result


def collect(g,dev=False):
    a=load(OUT/f'pred{g}.npz')
    w=group(g,dev)[:len(a['pred'])]
    started=process_time()
    data={}
    f,r=anchor(3)
    pol=[]
    for i,v in enumerate(w):
        assert sha(v)==a['model'][i]
        flags=policy.checks(v,f,r,a['flow'][i,3],[2340620 if dev else 2352000,g,i])
        assert digest(**flags)==a['signs'][i]
        rates=policy.evaluate(v,f,flags,[2340621 if dev else 2352001,g,i],32)
        np.testing.assert_allclose(rates[:,[0,1,4,10]].T,a['policy'][i],atol=1e-14)
        pol.append(rates)
    data['policy']=np.stack(pol)
    for j,(k,parent) in enumerate(PANELS):
        size=min(len(w),48) if parent else len(w)
        start=5*j
        n=32 if k==3 else 16
        group_rows=[]
        for i,v in enumerate(w[:size]):
            row=summarize(v,k,parent,a['rays'][i,start:start+5],
                          [2340622 if dev else 2352002,g,i,j],n)
            group_rows.append(row)
            if (i+1)%32==0:
                print('conditional',g,j,i+1,round(process_time()-started,2),flush=True)
        for name in group_rows[0]:
            data[f'{j}_{name}']=np.stack([x[name] for x in group_rows])
    return data


if __name__=='__main__':
    dev=sys.argv[1]=='dev'
    for g in ([1] if dev else map(int,sys.argv[1:])):
        a=collect(g,dev)
        save(OUT/f'cond{g}.npz',**a)
        print('conditional',g,digest(**a),flush=True)
