import os; os.environ["OPENBLAS_NUM_THREADS"]="4"
import numpy as np; from sklearn.ensemble import ExtraTreesRegressor; from sklearn.model_selection import cross_val_predict,KFold
z=np.load("/tmp/lh/why/census.npz"); m=np.load("/tmp/lh/why/memory.npz"); V=z["v"]; names=list(z["names"]); ag=list(z["ages"]); F=z["curve"][:,23:32].mean(1); rk=lambda v:np.argsort(np.argsort(v)).astype(float); r2=lambda p:1-((F-p)**2).sum()/((F-F.mean())**2).sum()
def part(u,c,y=F):
    C=np.stack([np.ones(len(y))]+[rk(q) for q in c],1); f=lambda v:rk(v)-C@np.linalg.lstsq(C,rk(v),rcond=None)[0]; return np.corrcoef(f(u),f(y))[0,1]
for t in (1024,2048,4096,8192):
    a=ag.index(t); T=V[a].T; M=m[str(t)].reshape(4096,-1); hoard=m[str(t)][:,0].sum(1); acc=T[:,names.index("accuracy")]; w2=T[:,names.index("memory holds: where the 2nd was")]; on=T[:,names.index("always on (share of voice)")]
    fit=lambda X:r2(cross_val_predict(ExtraTreesRegressor(200,min_samples_leaf=5,max_features=.35,n_jobs=5,random_state=0),X,F,cv=KFold(5,shuffle=True,random_state=1)))
    print(f"step {t}: held-out R2 census {fit(T):.3f}, census + memory {fit(np.c_[T,M,hoard]):.3f} | at equal accuracy, rank corr with wealth: hoarding {part(hoard,[acc]):+.2f}, knows where 2nd was {part(w2,[acc]):+.2f}, always on {part(on,[acc]):+.2f} | hoarding with accuracy, always-on and 2nd held equal {part(hoard,[acc,on,w2]):+.2f}, where-2nd likewise {part(w2,[acc,on,hoard]):+.2f}",flush=True)
