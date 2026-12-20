"""Same ordinary continuation from step 8192 for all paired counterfactuals."""
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
from az.learner import advance
from study import (HERE, B, BEGIN, STEP, END, FORK, CHUNK, grade, elapsed,
                   warm, load, save, cost, digest, rng)
from probe import NAMES, YOKES, DUP, R, I, score, panels

SHOCK = 32
COUNT = len(NAMES)

def tracked(u,t,x,target=None):
    """Change only the post-Adam recurrent displacement. m,v stay native."""
    trace=np.empty((len(x),3))
    for j in range(len(x)):
        old=u[0,R].astype(float)
        advance(u,t+j,x[j:j+1])
        delta=u[0,R]-old
        before=np.sqrt(delta@delta)
        after=before
        if target is not None:
            u[0,R]=old+(target[j]/before)*delta
            diff=u[0,R]-old
            after=np.sqrt(diff@diff)
        trace[j]=before,after,0 if target is None else abs(after/target[j]-1)
    return trace

def run(i):
    start=elapsed()
    z=load(HERE/".tmp"/f"prefix{i}.npz")
    p=load(HERE/".tmp"/f"pre{i}.npz")
    w=p["out"]
    np.testing.assert_array_equal(z["states"][-1],w[0])
    native=list(z["states"][:,:,0])
    tail=rng(i,2)
    valid=[rng(i,3),rng(i,4)]
    f=[rng(i,5)] # Disjoint shock panel comes after train and test panels.
    _,test=panels(i)
    f[0].normal(size=(2,len(test[1]),10))
    checks=np.zeros((END//STEP,3,2),int)
    meter=np.zeros(((END-BEGIN)//STEP,COUNT,3,2))
    draw=np.zeros(((END-BEGIN)//STEP,2))
    evaluation=np.zeros((END//STEP,2))
    for j,weights in enumerate(native):
        a=elapsed()
        checks[j]=grade(weights,valid)
        evaluation[j]=elapsed()-a
    trace=np.zeros((2,3,FORK,3))
    snapshots=[]
    ages=[]
    extras=[]
    for r in range(0,END-BEGIN,CHUNK):
        a=elapsed()
        batch=tail.standard_normal((CHUNK,10,B),dtype="f")
        draw[r//STEP]+=elapsed()-a
        parts=(batch[:SHOCK],batch[SHOCK:]) if r==0 else (batch,)
        u=r
        for x in parts:
            t=BEGIN+u
            sc=meter[r//STEP]
            if r<FORK:
                for k,(donor,matched) in enumerate(YOKES):
                    a=elapsed()
                    rec=tracked(w[donor,I],t,x)
                    sc[donor,I]+=elapsed()-a
                    trace[k,I,u:u+len(x)]=rec
                    w[matched,I]=w[donor,I]
                    for j in range(2):
                        a=elapsed()
                        rec2=tracked(w[matched,j],t,x,rec[:,0])
                        sc[matched,j]+=elapsed()-a
                        trace[k,j,u:u+len(x)]=rec2
                for a1 in range(COUNT):
                    if a1 in (5,8):
                        continue
                    for j in range(3):
                        if j==I and a1 in (0,1,7):
                            continue
                        a=elapsed()
                        advance(w[a1,j],t,x)
                        sc[a1,j]+=elapsed()-a
                w[1,I]=w[0,I]
            else:
                for j in range(3):
                    a=elapsed()
                    advance(w[0,j],t,x)
                    sc[0,j]+=elapsed()-a
            u+=len(x)
            if u%STEP==0 or u==SHOCK:
                assert np.isfinite(w).all()
                n=(BEGIN+u-1)//STEP
                a=elapsed()
                if u<=FORK:
                    for child,parent in DUP.items():
                        np.testing.assert_array_equal(w[child,I],w[parent,I])
                    ages.append(u)
                    snapshots.append(w[:,:,0].copy())
                    g=grade(w[:,:,0],f if u==SHOCK else valid)
                    extras.append(g)
                    if u==STEP:
                        after=np.array([score(row.astype(float),*test) for row in w[0,:,0]])
                    if u==FORK:
                        final=digest(w)
                    g=g[0]
                else:
                    g=grade(w[0,:,0],valid)
                if u%STEP==0:
                    native.append(w[0,:,0].copy())
                    checks[n]=g
                evaluation[n]+=elapsed()-a
    assert trace[:,:,:,2].max()<1e-3
    assert len(native)==END//STEP and np.all(np.array(ages)==[32,512,1024,1536,2048])
    assert np.array_equal(np.array(extras)[1:,0],checks[BEGIN//STEP:(BEGIN+FORK)//STEP])
    # Save pulse lengths, total lengths and worst relative yoke error.
    report=np.stack([trace[:,:,:1].mean(2),trace[:,:,:32].mean(2),trace.mean(2),trace.max(2)],2)
    data=dict(native=np.array(native),checks=checks,after=after,extra=np.array(extras),
              terminal=digest(w[0]),match=report,draw=draw,tailtime=meter,evaltime=evaluation,
              forkhash=final,shock=snapshots[0],fork=snapshots[-1],wall=elapsed()-start)
    save(HERE/".tmp"/f"tail{i}.npz",**data)
    return i,final,data["wall"],report[:,:,:,2].max()

if __name__=="__main__":
    warm()
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for rec in pool.map(run,range(int(sys.argv[2]),int(sys.argv[3]))):
            print("suffix",*rec,flush=True)
            cost()
