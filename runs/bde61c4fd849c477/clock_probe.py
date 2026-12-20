"""Immediate recurrent gradient and optimizer response on 16 independent release batches."""
import sys
import numpy as np
from az.learner import advance
from probe import R,shared_v
from study import HERE,load,cost
from inference import Bands,scores

METRICS=("Q","batchGradNorm","sqrtSumV","mNorm","deltaR","m0DeltaR","vIDeltaR","mAlign")
T=8192

def estimate(s,i):
    g=np.random.default_rng(5658400+i)
    batches=g.standard_normal((16,10,1024),dtype="f")
    norms=[]
    err=0.
    lr=.01*(T/16384)*(.01**(2*T/1048576))
    for state in s:
        w,m,v=state[:,R].astype(float)
        data=[]
        for j in range(len(batches)):
            nxt=state.copy()
            batch=batches[j:j+1]
            advance(nxt,T,batch)
            grad=10*(nxt[1,R].astype(float)-.9*m)
            def increment(first,second):
                num=(.9*first+.1*grad)/(1-.9**(T+1))
                den=np.sqrt((.999*second+.001*grad**2)/(1-.999**(T+1)))
                return -.001*lr*w-lr*num/(den+1e-8)
            vec=np.stack([increment(m,v),increment(0,v),increment(m,shared_v(s)[R])])
            if j==0:
                check=state.copy()
                check[1]=0
                advance(check,T,batch)
                ref=state.copy()
                ref[2]=shared_v(s)
                advance(ref,T,batch)
                diff=np.stack([z[0,R]-w for z in [nxt,check,ref]])-vec
                err=max(err,np.abs(diff).max())
            lengths=np.linalg.norm(vec,axis=1)
            data.append([grad@grad,*lengths,(m@grad)/(np.linalg.norm(m)*np.linalg.norm(grad))])
        a,b,c,d,e=np.mean(data,axis=0)
        denom=np.sqrt(v.sum()/(1-.999**T))
        norms.append([np.sqrt(a)/denom,np.sqrt(a),denom,np.linalg.norm(m),b,c,d,e])
    return np.array(norms),err

def report(z,record):
    q=record["metrics"]
    b=Bands(len(q))
    _,_,a=scores(z)
    outcome=a[:,-1,0,0]-a[:,-1,0,1]
    print("Exploratory clocks, 16 independent t8192 forks from each state. PCG64 5658400+i.")
    print("Q²=sum E(g_R²) / sum bias-corrected v_R. mAlign is gradient cosine with old m.")
    print("Worst update formula discrepancy on first independent batch vs stock",record["errors"].max())
    print("Means, medians, E-H, E-I, I-H intervals and correlation of E-H log-ratio with native +2048 gap")
    for j,name in enumerate(METRICS):
        x=q[:,:,j]
        r=x if name=="mAlign" else np.log(x)
        corr=b.corr(r[:,0]-r[:,1],outcome)
        print(name,x.mean(0),np.median(x,axis=0),b.point(x[:,0]-x[:,1]),
              b.point(x[:,0]-x[:,2]),b.point(x[:,2]-x[:,1]),corr[0],np.quantile(corr[1:],[.025,.975]))

if __name__=="__main__":
    z=load(HERE/"data.npz")
    path=HERE/"clock.npz"
    if sys.argv[1]=="measure":
        metrics,errors=map(np.array,zip(*(estimate(s,i) for i,s in enumerate(z["release"]))))
        assert np.isfinite(metrics).all()
        np.savez(path,metrics=metrics,errors=errors)
        cost()
    report(z,load(path))
