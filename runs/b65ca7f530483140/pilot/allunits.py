"""Development: exchange every unit in turn between pairs of siblings with a large later gap. usage: AGE PAIRS START..."""
import sys; sys.path[:0]=["runs/b65ca7f530483140"]
from common import *
age,P=int(sys.argv[2]),int(sys.argv[3]); out=sys.argv[1]
for start in map(int,sys.argv[4:]):
    z=np.load(f"{out}/family-{start}.npz"); y=late(z["acc"]); S=z[f"s{age}"]; o=np.argsort(y); n=len(y); g=np.random.default_rng([5807000,start]); lo,hi=g.permutation(o[:n//3])[:P],g.permutation(o[-n//3:])[:P]; A=[]
    for a,b in zip(hi,lo):
        A+=[S[a],S[b]]
        for u in range(16):
            m=unit(u)
            for h,d in ((a,b),(b,a)): w=S[h].copy(); w[:,m]=S[d][:,m]; A.append(w)
    acc,_=future(A,start,1,begin=age); np.savez(f"{out}/allunits-{age}-{start}.npz",acc=acc.reshape(P,17,2,-1),hi=hi,lo=lo); print(start,"done",flush=True)
