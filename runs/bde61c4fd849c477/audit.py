"""Rebuild decisive paths, panel choices and the crossing metric independently."""
from hashlib import sha256
import sys
import time
import numpy as np
from scipy.special import logsumexp
from az.learner import advance
from az import zoo
from experiments.lessons.choose import select
from experiments.lessons.measure import hit
from gate import reference, check_probe, step
from probe import prerelease,release_checks
from study import HERE,load,digest,cost

def prefix(z,i):
    g=np.random.default_rng(5651000+i)
    u=np.zeros((3,3,432),np.float32)
    u[:,0]=zoo.flat(zoo.initialize(5650000+i))
    h=sha256()
    errors=[]
    checkpoints=[]
    for t in range(0,8192,128):
        x=g.standard_normal((128,2,10,1024),dtype="f")
        for j in [0,1]:
            copy=u[j].copy()
            mask=select(copy,t,x,["easy","-easy"][j])
            h.update(np.packbits(mask))
            if t in (0,1024,4096,8064):
                rows=x[0].transpose(0,2,1).reshape(-1,10).astype(float)
                _,v=reference(u[j,0],rows)
                winners=np.argsort(rows,axis=1,kind="stable")[:,-2]
                values=v.numpy()
                true=values[np.arange(len(winners)),winners]
                values[np.arange(len(winners)),winners]=-np.inf
                q=true-logsumexp(values,axis=1)
                ext=(1-2*j)*(q[1024:]-q[:1024])
                diff=mask[0]!=(ext>0)
                errors.append((int(diff.sum()),np.max(abs(ext[diff]),initial=0.)))
            # Direct paired indexing, bypassing the selection update and chosen().
            y=x[np.arange(128)[:,None],mask,np.s_[:],np.arange(1024)[None,:]]
            advance(u[j],t,y.transpose(0,2,1).copy())
            np.testing.assert_array_equal(u[j],copy)
        advance(u[2],t,np.ascontiguousarray(x[:,0]))
        if (t+128)%512==0:
            checkpoints.append(u.copy())
    assert h.hexdigest()==z["selections"][i]
    assert digest(np.array(checkpoints))==z["prehash"][i]
    np.testing.assert_array_equal(u,z["release"][i])
    print("prefix",i,"all selected rows and all W,m,v hashes exact. FP64 sample selector disagreements",
          sum(e[0] for e in errors),"/8192, max separation",max(e[1] for e in errors),flush=True)
    assert max(e[1] for e in errors)<2e-4
    return u

def return_path(z,i,full):
    start=time.process_time()
    s=prefix(z,i)
    p=prerelease(i,s)
    release_checks(p)
    independent=check_probe(i,p)
    u=p["out"]
    assert digest(u)==z["reset"][i]
    for k in ("sc","quart","factors","mixedfit","check"):
        np.testing.assert_allclose(p[k],z[k][i],rtol=1e-10,atol=1e-11)
    g=np.random.default_rng(5652000+i)
    batch=g.standard_normal((2048,10,1024),dtype="f")
    for j,copy in enumerate(independent):
        if not np.array_equal(copy,u[7,j]):
            obs=[np.random.default_rng(key+i) for key in (5653000,5654000)]
            for tick in range(20):
                panel=np.vstack([g.normal(size=(16384,10)) for g in obs])
                if tick not in [15,19]:
                    continue
                if tick==19:
                    advance(copy,8192,batch)
                ref=u[7,j,0] if tick==15 else z["fork"][i,7,j]
                pred=classify(copy[0],panel)
                orig=classify(ref,panel)
                labels=panel.argsort(1)[:,-2]
                print("1 ULP replay at",i,j,(tick+1)*512,"switches",np.sum(pred!=orig),
                      "/32768; net hits",np.sum(pred==labels)-np.sum(orig==labels),
                      "max |dW|",np.abs(copy[0]-ref).max(),flush=True)
    errs=np.array([step(u[k,j],batch[:1]) for j in range(3) for k in (0,7)])
    print("Torch gradient and analytic AdamW max differences W,m,v",errs.max(0),flush=True)
    # Independently compute the first 2048 steps, directly tick the two matched
    # counterfactuals, all other arms with different blocking from suffix.py.
    shock=np.empty_like(u[:,:,0])
    for k in range(9):
        if k in [5,8]:
            continue
        advance_range=(0,1) if k in [0,7] else (0,1,2)
        for j in advance_range:
            advance(u[k,j],8192,batch[:32])
            shock[k,j]=u[k,j,0]
            advance(u[k,j],8224,batch[32:])
    worst=0
    for donor,link in [(0,5),(7,8)]:
        for t in range(len(batch)):
            old=u[link,:,0,16:272].astype(float)
            for j in range(3):
                advance(u[link,j],8192+t,batch[t:t+1])
            steps=u[link,:,0,16:272]-old
            lengths=np.sqrt((steps**2).sum(1))
            u[link,:2,0,16:272]=old[:2]+steps[:2]*(lengths[2]/lengths[:2])[:,None]
            observed=np.sqrt(((u[link,:2,0,16:272]-old[:2])**2).sum(1))
            worst=max(worst,float(np.max(abs(observed/lengths[2]-1))))
            if t==31:
                shock[link]=u[link,:,0]
                shock[donor,2]=u[link,2,0]
        u[donor,2]=u[link,2]
    np.testing.assert_array_equal(shock,z["shock"][i])
    np.testing.assert_array_equal(u[:,:,0],z["fork"][i])
    assert digest(u)==z["forkhash"][i]
    print("return",i,"+32 W and +2048 W,m,v all forks exact, worst relative yoke discrepancy",worst,flush=True)
    if full:
        for j in range(20,48):
            x=g.standard_normal((512,10,1024),dtype="f")
            for r in u[0]:
                advance(r,j*512,x)
            np.testing.assert_array_equal(u[0,:,0],z["native"][i,j])
        assert digest(u[0])==z["terminal"][i]
        print("full +16384 terminal replay exact")
    print("CPU",time.process_time()-start,flush=True)

def crossing(counts):
    # Scan backwards. The oldest member of the earliest valid streak wins.
    t=24064
    streak=0
    for j,c in reversed(list(enumerate(counts))):
        streak=streak+1 if 4*int(c.sum())>=3*32768 else 0
        if streak>=3:
            t=(j+1)*512
    return t

def crossing_test(z):
    a=z["checks"]
    old=hit(a.mean(-1).swapaxes(1,2)/16384)
    manual=np.array([[crossing(x[:,j]) for j in range(3)] for x in a])
    np.testing.assert_array_equal(old,manual)
    print("manual integer reverse streak for all",old.size,"trajectories, T means",old.mean(0),"misses",(old==24064).sum(0))
    print("H-E first-of-three mean",(old[:,1]-old[:,0]).mean(),"I-E",(old[:,2]-old[:,0]).mean())

def classify(w,x):
    # Matrix multiplication is independent of the SIMD choices kernel.
    a=w[:16].astype(float)[:,None]
    r=w[16:272].reshape(16,16).astype(float)
    o=w[272:].reshape(10,16).astype(float)
    pred=[]
    for rows in np.split(x,8):
        h=np.zeros((16,len(rows)))
        for val in rows.T:
            h=r@h+val*a
            np.maximum(0,h,out=h)
        pred.append(np.argmax(o@h,axis=0))
    return np.concatenate(pred)

def assess(z,indices,all_arms=False,full=False):
    before=time.process_time()
    total=0
    for i in indices:
        rngs=[np.random.default_rng(k+i) for k in [5653000,5654000]]
        for j in range(48 if full else 20):
            if not full and j<19:
                for g in rngs:
                    g.standard_normal((16384,10))
                continue
            x=np.vstack([g.standard_normal((16384,10)) for g in rngs])
            truth=np.argpartition(x,-2,axis=1)[:,-2]
            if j==19:
                sel=list(range(9)) if all_arms else [0,7,8]
                weights=z["fork"][i,sel]
                goal=z["extra"][i,-1,sel]
            else:
                weights=z["native"][i,j]
                goal=z["checks"][i,j]
            for w,expected in zip(weights.reshape(-1,432),goal.reshape(-1,2),strict=True):
                pred=classify(w,x)
                real=(pred==truth).reshape(2,-1).sum(1)
                np.testing.assert_array_equal(real,expected)
                total+=len(x)
    print("independent NumPy matrix recurrence and partition,",total,"decisions, all panel counts exact.",
          "CPU",time.process_time()-before,flush=True)

if __name__=="__main__":
    z=load(HERE/"data.npz")
    mode=sys.argv[1]
    if mode=="replay":
        for i in map(int,sys.argv[2:]):
            return_path(z,i,i==0)
    elif mode=="panels":
        crossing_test(z)
        assess(z,[0,74],True,True)
    elif mode=="endpoint":
        assess(z,range(len(z["checks"])),len(sys.argv)>2,False)
    else:
        raise ValueError(mode)
    cost()
