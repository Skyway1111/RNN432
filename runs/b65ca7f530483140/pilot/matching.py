"""Development: are same-side donors close enough, and how early can a unit's later side be read?"""
import sys; sys.path[:0]=["runs/b65ca7f530483140"]
from common import *; from swap import design
np.set_printoptions(precision=2,suppress=True,linewidth=200)
def auc(p,h): r=np.argsort(np.argsort(p)); a=h.sum(); return (r[h].sum()-a*(a-1)/2)/(a*(~h).sum())
G=[];A={4096:[],6144:[]}
for f in sys.argv[1:]:
    z=np.load(f); a4,a6,a8=(activity(z[k][:,0]) for k in ("s4096","s6144","s8192")); S=z["s6144"][:,0]; P=design(S,a6,int(f[-11:-4]),16)
    for p in P:
        G.append(len(p["group"])); 
        for h,o,(c1,cg) in ((p["a"],p["b"],p["twin"][0]),(p["b"],p["a"],p["twin"][1])): G and A.setdefault("miss",[]).append((np.abs(a6[c1]-a6[h])[p["top"]],np.abs(a6[cg]-a6[h])[p["group"]].max() if len(p["group"]) else 0,np.linalg.norm(S[h]-S[o])/np.linalg.norm(S[h]),np.linalg.norm(S[h]-S[cg])/np.linalg.norm(S[h]),p["d"].max()))
    for u in range(16):
        g=a8[:,u]<.9
        if 4<=g.sum()<=len(g)-4: [A[t].append(auc(-a[:,u],g)) for t,a in ((4096,a4),(6144,a6))]
print("forked units per random pair",np.bincount(G),"mean",np.mean(G)); m=np.array(A["miss"]); print("same-side mismatch: top unit median/90%",np.percentile(m[:,0],[50,90]),"group",np.percentile(m[:,1],[50,90]),"| distance to opposite donor",np.median(m[:,2]).round(2),"to same-side donor",np.median(m[:,3]).round(2),"| largest disagreement median",np.median(m[:,4]))
for t in (4096,6144): print(f"side at 8,192 (on under 90% of inputs) from the unit's own on-share at {t}: mean AUC {np.mean(A[t]):.2f} over {len(A[t])} units, middle half {np.percentile(A[t],[25,75])}")
