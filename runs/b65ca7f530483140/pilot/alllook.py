"""Development: how the later gap between two siblings is spread over their 16 units."""
import sys; sys.path[:0]=["runs/b65ca7f530483140"]
from common import *; from sides import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
out,age=sys.argv[1],int(sys.argv[2])
for start in map(int,sys.argv[3:]):
    f=np.load(f"{out}/family-{start}.npz"); y0=late(f["acc"]); z=np.load(f"{out}/allunits-{age}-{start}.npz"); c=z["acc"]; L=c[...,-9:].mean(-1); act=activity(f[f"s{age}"][:,0]); act8=activity(f["s8192"][:,0]); W=f[f"s{age}"][:,0]
    print(f"\n{start}: siblings later accuracy {y0.mean():.3f} sd {y0.std():.3f}")
    for p,(a,b) in enumerate(zip(z["hi"],z["lo"])):
        gap=L[p,0,0]-L[p,0,1]; down=(L[p,0,0]-L[p,1:,0])/gap; up=(L[p,1:,1]-L[p,0,1])/gap; d=np.linalg.norm(W[a]-W[b])/np.linalg.norm(W[a])
        print(f" pair {a}/{b}: gap future0 {y0[a]-y0[b]:.3f} future1 {gap:.3f} distance {d:.2f}; sum of moved shares {((up+down)/2).sum():.2f}"); print("   better host loses",down); print("   worse host gains ",up); print("   on-share better  ",act[a]); print("   on-share worse   ",act[b])
