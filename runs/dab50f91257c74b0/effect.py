"""Post hoc common-random-number iid control for paired differences."""
import sys
from time import process_time
from itertools import combinations

import numpy as np

from common import CAPS,ROOT,STREAM,dev,read,weights,write
from direct import classify,independent
from scores import Panel,paired_diff,ratio

TRIOS=((0,1,2),(7,13,15),(8,14,16),(0,17,19),(1,18,20))
PAIRS=tuple(combinations(range(3),2))
HALF=2**18
BLOCK=32768


def common(ws,seed,check=False):
    rng=STREAM(seed)
    flat=[w.flat() for w in ws]
    shared=[]
    for j in range(HALF//BLOCK):
        x=rng.standard_normal((10,BLOCK))
        z=[classify(w,x) for w in flat]
        if check and j==0:
            for w,a in zip(ws,z):
                np.testing.assert_array_equal(a,independent(w,x))
        assert all(np.array_equal(a[1],z[0][1]) for a in z)
        shared.append(np.stack([np.stack([a[0]==a[1],a[3]]) for a in z]))
    v=np.concatenate(shared,axis=2)
    values=[]
    for a,b in PAIRS:
        d=v[a,0]-v[b,0]
        split=d.cumsum()
        paid=(v[a,1]+v[b,1]).cumsum()+544
        k=np.searchsorted(paid,2*CAPS,side="right")
        assert np.all(k>0) and k[-1]<HALF
        assert np.all(paid[k-1]<=2*CAPS) and np.all(paid[k]>2*CAPS)
        values.append(np.stack([np.full(len(k),d.sum()),np.full(len(k),abs(d).sum()),
                                np.full(len(k),paid[-1]-544),split[CAPS//2880-1],split[k-1],k]))
    return np.stack(values)


def run(test):
    if test:
        z=common([dev(0),dev(0),dev(3)],[2258030,0],True)
        assert np.all(z[0,:2]==0) and np.array_equal(z[1],z[2])
        print("Development shared-input equivalence passed",process_time())
        return
    results={}
    for j,trio in enumerate(TRIOS):
        v=[]
        for i in range(192 if j==0 else 64):
            ws=[weights(g,i) for g in trio]
            v.append([common(ws,[2248030,j,i,h]) for h in range(2)])
            if i%32==31:
                print(trio,i+1,process_time(),flush=True)
        results[f"group{j}"]=np.array(v)
    write(ROOT/"common.npz",**results)


def score(p):
    values=read(ROOT/"common.npz")
    n=2*HALF
    print("\nExploratory paired effects vs iid evaluated on common inputs. Cost paid for both networks.")
    for j,trio in enumerate(TRIOS):
        z=values[f"group{j}"]
        for k,(a,b) in enumerate(PAIRS):
            g,h=trio[a],trio[b]
            records=z[:,:,k]
            total=records.sum(1)
            v=(total[:,1,0]-total[:,0,0]**2/n)/(n-1)
            avg=total[:,2,0]/n
            for u in (3,6):
                dense=v/(CAPS[u]//2880)
                active=v/((2*CAPS[u]-544)//avg)
                d,y,clear,loss,ind=paired_diff(p[g],p[h],u,"refined")
                assert len(d)==len(v)
                m=len(d)
                sample=records[:,:,3,u]/(CAPS[u]//2880)
                s2=p[g].se[:m]**2+p[h].se[:m]**2
                observed=((sample-d[:,None])**2).mean(1)-s2
                direct=total[:,0,0]/n
                alt=(y-direct)**2-v/n
                print(g,h,CAPS[u],"CRN/iid",round(dense.mean()/ind.mean(),4),
                      "empirical CRN / analytic",round(observed.mean()/dense.mean(),4),
                      "refined",ratio(loss,dense),"active",ratio(loss,active),
                      "rerate with common targets",ratio(alt,dense),
                      "plain",ratio(paired_diff(p[g],p[h],u,"plain")[3],dense),
                      "stagger",ratio(paired_diff(p[g],p[h],u,"stagger")[3],dense))


if __name__=="__main__":
    if sys.argv[1]=="score":
        score({g:Panel(g) for g in set(sum(TRIOS,()))})
    else:
        run(sys.argv[1]=="dev")
