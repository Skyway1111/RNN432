"""Development look at forks among twins: how many, how early, and how much of later accuracy their sides explain."""
import sys; sys.path[:0]=["runs/b65ca7f530483140"]
from common import *; from sides import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
def loo(X,y,lam=1.0):
    X=(X-X.mean(0))/(X.std(0)+1e-9); X=np.c_[np.ones(len(y)),X]; P=np.diag([0]+[lam]*(X.shape[1]-1)); Hm=X@np.linalg.solve(X.T@X+P,X.T); r=(y-Hm@y)/(1-np.diag(Hm)); r0=(y-y.mean())*len(y)/(len(y)-1); return 1-(r**2).sum()/(r0**2).sum()
Ys=[]
for f in sys.argv[1:]:
    z=np.load(f); y=late(z["acc"]); Ys.append(y); print("\n",f.split("/")[-1],"later accuracy",y.mean().round(3),"sd",y.std().round(4),"two-group share",round(split(y)[1],1),"hist",np.histogram(y,10)[0])
    for age in ("s4096","s6144","s8192"):
        W=z[age][:,0]; F=forks(W); act=activity(W)
        X=np.stack([v*1. for v in F.values()],1) if F else np.zeros((len(y),1)); print(" ",age,"forks",{u:(int(v.sum()),round(float(y[v].mean()-y[~v].mean()),3),"on %.2f/%.2f"%(act[v,u].mean(),act[~v,u].mean())) for u,v in F.items()},"LOO R2 sides %.2f, activity of all 16 units %.2f, all weights %.2f"%(loo(X,y),loo(act,y,5.),loo(W.astype(float),y,300.)))
Y=np.array(Ys); print("\nvariance within starts (early data)",Y.var(1,ddof=1).mean(),"between starts",Y.mean(1).var(ddof=1)-Y.var(1,ddof=1).mean()/Y.shape[1])
