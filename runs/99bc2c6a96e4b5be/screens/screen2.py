import os; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/tmp/lh"); import numpy as np; from inside import *; from feat import r2
from sklearn.ensemble import ExtraTreesRegressor; from sklearn.model_selection import GroupKFold,cross_val_predict; from sklearn.decomposition import PCA
a=int(sys.argv[1]); Z=[np.load(f"/tmp/lh/states/{n}.npz") for n in range(192)]
S=np.concatenate([z["S"][:,a,0] for z in Z]); T=np.concatenate([z["T"] for z in Z]).astype(float); grp=np.repeat(range(192),8)
F=internal(S); V=families(S)
F["everything inside"]=np.concatenate(list(F.values()),1)
F["echo test"]=V["pulse map"]; f=V["function on 512 inputs"]; F["behaviour, 40 directions"]=PCA(40,random_state=0).fit_transform(f)
F["inside + behaviour"]=np.concatenate([F["everything inside"],V["pulse sizes"],V["own-slot votes"],V["unit gains"],V["sign paths"],F["behaviour, 40 directions"]],1)
o=[]
for k,x in F.items():
    p=cross_val_predict(ExtraTreesRegressor(300,min_samples_leaf=4,max_features=.35,random_state=0),x,T,groups=grp,cv=GroupKFold(8)); o.append(r2(T,p))
np.savez(f"/tmp/lh/screen2-{a}.npz",names=list(F),r=o)
