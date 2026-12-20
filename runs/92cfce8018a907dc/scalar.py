"""Cheap standalone baselines and out-of-sample tests for harmful controls."""
import csv
import sys
from time import perf_counter,process_time
from control import *
from projection import logits

LENGTH=32768


def assess(w,c,z,r):
    a,b,rv,_=anchor(w,c)
    m,d=linear(a,b,z,.5,c.y<rv)
    x=c.assemble(np.broadcast_to(Q(.5*c.p[:,None]),(c.n,7)))
    L=logits(w,x[:,None])[:,0]
    soft=1/np.exp(L-L[c.i,c.y,None]).sum(1)
    est={'A':m,'hard':(a>0).astype(float),'softmax':soft}
    for k in (.25,.5,1.,2.,4.,8.):
        est['phi'+str(k)]=F(a/k)
    y=np.equal(*panel(w,c.inputs(z))).astype(float)
    p=y.mean(1)
    v=y.var(1,ddof=1).mean()
    out={'V':v,'ties':np.sum(a==0),'flat':np.sum(norm(b)==0)}
    for name,value in est.items():
        out['mse_'+name]=((value-p)**2).mean()-v/z.shape[1]
        out['bias_'+name]=(value-p).mean()
    # A separate screening test. Save independent validation results for every model.
    cov=((y-p[:,None])*d).sum(1)/(z.shape[1]-1)
    i=cov.argmin()
    ctx=Context(*(v[i:i+1] for v in c))
    ztest=r.standard_normal((1,LENGTH,7))
    mm,dd=linear(a[i:i+1],b[i:i+1],ztest,.5)
    actual=np.equal(*panel(w,ctx.inputs(ztest))).astype(float)
    pairs=.5*(actual[:,::2]-actual[:,1::2])*(dd[:,::2]-dd[:,1::2])
    out.update(selected=i,screen=cov[i],verify=pairs.mean(),se=pairs.std(ddof=1)/np.sqrt(pairs.size),
               actual=actual.mean(),pred=mm[0],margin=a[i],slope=norm(b)[i])
    # Negative part lower bound: sign from one half applied to the other half's covariance.
    ys,ds=[v.reshape(c.n,2,-1) for v in (y,d)]
    cv=((ys-ys.mean(2,keepdims=True))*ds).sum(2)/(ys.shape[2]-1)
    out['negweight']=np.mean((cv<0)*(-cv[:,::-1]))
    out['grossweight']=np.mean(cv)
    return out


def main(where,pilot=False,quick=False):
    jobs=list(cases())
    if pilot:
        jobs=[(0,3,2),(5,3,2)]
    elif quick:
        jobs=[(0,0,1),(0,0,2),(2,J,0),(5,7,2)]
    p=DIR/where/('scalarpilot.tsv' if pilot else 'scalar.tsv')
    start=process_time();t=perf_counter()
    with p.open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        for i,(b,j,s) in enumerate(jobs):
            r=rng([(5616400 if pilot else 5616300)+b,j])
            c=contexts(r.standard_normal((1024,10)))
            z=r.standard_normal((1024,32,7))
            w=weights(b,j,SCALES[s],pilot)
            v=rng([(5616600 if pilot else 5616500)+b,j])
            row=assess(w,c,z,v)
            if not i:
                writer.writerow(['b','j','s',*row])
            writer.writerow([b,j,s,*row.values()])
            if i%40==0 or i+1==len(jobs):
                print('scalar',i+1,'of',len(jobs),'CPU %.2f wall %.2f'%(process_time()-start,perf_counter()-t),flush=True)
    print(hashlib.sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]=='pilot',sys.argv[2]=='quick')
