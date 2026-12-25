import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
r=lambda a,b:np.corrcoef(a,b)[0,1]
A="a/runs/8b1a0958aae58f03/data/"; G="a/runs/7733d158f375c081/data/"
z=np.load(A+"shake.npz"); c=z["curves"]; print("shake",{k:z[k].shape for k in z.files})
st=4096+512*(np.arange(c.shape[-1])+1); late=(st>=12288)&(st<=16384); L=c[...,late].mean(-1).astype(float)
sc=np.load(A+"screen.npz"); I=sc["intact"]; s2=4096+512*(np.arange(I.shape[-1])+1); Li=I[:,(s2>=12288)&(s2<=16384)].mean(-1)
print("between-start var",Li.var(),"sd",Li.std())
w=np.array([[L[n,s].var() for s in range(2)] for n in range(8)]); print("within-shake var / between",(w.mean(1)/Li.var()),"mean",w.mean()/Li.var())
print("share of between-start variance reproducible across streams in shakes:",[round(r(L[n,0],L[n,1]),2) if c.shape[1]==2 and np.allclose(1,1) else None for n in range(8)],"(different shakes per stream, so ~0 expected)")
# distribution shape
from math import sqrt
def bim(x): x=(x-x.mean())/x.std(); n=len(x); g=(x**3).mean(); k=(x**4).mean(); return g,k-3,(g*g+1)/k
for n in range(8): print(n,"mean",L[n].mean().round(3),"sd",L[n].std(1),"skew,exkurt,bimodality(>.555 suggests two clumps)",np.round(bim(L[n,0]),2),np.round(bim(L[n,1]),2),"pct 1,10,50,90,99",np.percentile(L[n,0],[1,10,50,90,99]))
# pushes: fate retained
P=sc["pushed"]; Lp=P[...,(s2>=12288)&(s2<=16384)].mean(-1); print("push fate corr",{str(n):[round(r(Lp[i,k],Li),3) for k in (0,1)] for i,n in enumerate(sc["names"])})
g=np.load(G+"gift.npz"); arms=list(g["arms"]); C=g["curves"]; s3=4096+512*(np.arange(C.shape[-1])+1); q=(s3>=12288)&(s3<=16384); Lg=C[:,:,q].mean(-1); base=g["rank"][:,q].mean(1)
print("\nGIFT: corr of later accuracy with intact copy on independent stream, slope, sd")
for i,a in enumerate(arms): print(f"  {a:18s} r {r(Lg[i],base):+.3f}  same-stream r with intact {r(Lg[i],Lg[0]):+.3f} slope {np.polyfit(Lg[0],Lg[i],1)[0]:.2f} sd {Lg[i].std():.3f}")
S0=g["start"]; print(" size of replacement at 4096: |dW|/|W|",{a:round(float(np.median(np.linalg.norm(S0[i]-S0[0],axis=1)/np.linalg.norm(S0[0],axis=1))),3) for i,a in enumerate(arms)})
for age,k in (("8192","mid"),("16384","end")):
    X=g[k]; print(" distance at",age,{a:round(float(np.median(np.linalg.norm(X[i]-X[0],axis=1)/np.linalg.norm(X[0],axis=1))),3) for i,a in enumerate(arms)})
