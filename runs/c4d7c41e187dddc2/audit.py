"""Independent arithmetic/score checks. All live histories are charged before the capped kernel runs."""
from panel import *
from scipy.special import ndtr,ndtri


def strict(w,c,budget,g):
    # Prepay every packed history, including ones never reached, and enforce the remaining cap in C++.
    repeats=((budget-4096)//45500).astype(int)
    q=free_slots(c)
    shifts=g.random((len(c),7,6))
    theta=(w[:16],w[16:272].reshape(16,16).T.copy(),w[272:].reshape(10,16).T.copy())
    naive=np.empty((len(c),7,3))
    capped=np.empty_like(naive)
    expense=np.zeros((len(c),5))
    for row,(i,j,k,a,b,u) in enumerate(c):
        n=repeats[row]
        xx=ndtri(np.maximum(1e-300,np.mod(sobol(6)[:n,None,:]+shifts[None,row],1)*ndtr(u)))
        history=np.empty((n,7,10))
        layout=np.array([i,j,k],dtype=np.int32)
        history[:,:,layout]=[a,b,u]
        for slot,pos in enumerate(q[row]):
            history[:,slot,pos]=u
            which=np.ones(10,dtype=bool)
            which[layout]=False
            which[pos]=False
            history[:,slot,which]=xx[:,slot]
        lines=np.tile(layout,(7*n,1))
        def evaluate(limit):
            z=np.zeros((n,7,8))
            live_kernel()(n*7,9.,*theta,history,lines,int(limit),z,0)
            return z
        total=evaluate(2**48)
        consumed=total[:,:,3].sum(1)
        old=4096+np.cumsum(consumed+4550)
        original=(old<=budget[row]).sum()
        paid=4096+n*4550
        hard=evaluate(budget[row]-paid)
        count=(hard[:,:,3]>0).all(1).sum()
        assert count==np.count_nonzero(paid+np.cumsum(consumed)<=budget[row])
        assert np.array_equal(hard[:count],total[:count])
        spend=paid+hard[:,:,3].sum() if count==n else budget[row]
        assert spend<=budget[row]
        denom=-np.diff(ndtr(-np.array([u,b,a,9.])))/ndtr(-u)
        naive[row]=total[:original,:,:3].mean(0)/denom if original else .5
        capped[row]=hard[:count,:,:3].mean(0)/denom if count else .5
        expense[row]=[old[-1],min(budget[row],old[-1]),spend,n-count,count]
    return naive,capped,expense


def smoke():
    b,j,s,w,c=next(models(True))
    base=solve(w,c,MAIN)[2][:,:3].sum(1).astype(int)+1024
    key=(5400092,j,s,9)
    old,_,_=live(w,c,base,rng(*key))
    replay,hard,cost=strict(w,c,base,rng(*key))
    np.testing.assert_allclose(old,replay,atol=1e-12,rtol=0)
    print("Prepaid lower histories, paid kernel agrees on all common rows",cost.mean(0))


def run():
    results=[]
    for idx,(b,j,s,w,c) in enumerate(models()):
        f=np.load(path("forecast",idx))
        t=np.load(path("truth",idx))
        y,z=np.stack([cond(v,c) for v in t["ref"]])
        m=cond(f["p"][M],c)
        cap=f["cost"][M,:,:3].sum(1).astype(int)
        old,hard,charge=strict(w,c,cap,rng(5405000+b,j,s,9))
        np.testing.assert_allclose(old,f["p"][9],atol=5e-12,rtol=0)
        np.testing.assert_equal(charge[:,1],f["cost"][9,:,0])
        a=cond(old,c)
        h=cond(hard,c)
        data=np.array([((m-y)*(m-z)).mean(),((a-y)*(a-z)).mean(),((h-y)*(h-z)).mean(),
                       cap.mean(),*charge[:,:4].mean(0),np.mean(charge[:,3]>0),np.mean(charge[:,4]==0)])
        results.append(data)
    data=np.stack(results).reshape(6,DIRECTIONS,2,-1)
    print("Live4 audit, all primary contexts, never use pilot truth for controls.")
    print("scale: projected MSE, original virtual prefix MSE, strict prepaid MSE, cap, total materialized work, virtual prefix work, enforced work, mean omitted rounds, interruption rate, fallback rate")
    for s,sigma in enumerate(SCALES):
        row=data[:,:,s].mean((0,1))
        print(sigma,*row,"projected/strict",row[0]/row[2])


if __name__=="__main__":
    globals()[sys.argv[2]]()
