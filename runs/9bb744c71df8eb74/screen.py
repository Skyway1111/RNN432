import sys; sys.path.insert(0,"runs/9bb744c71df8eb74")
import numpy as np
from features import features,NAMES
from az.learner import initial
from scipy.stats import spearmanr,rankdata
w=initial(5620032)[0]; v=w.copy(); c=np.exp(np.random.default_rng(0).normal(size=16)); v[:16]*=c; v[16:272]=(w[16:272].reshape(16,16)*c[:,None]/c).ravel(); v[272:]=(w[272:].reshape(10,16)/c).ravel()
print("rescaling error",abs(np.array(features(w))-features(v)).max())
SHARDS=sys.argv[1]
T=np.stack([np.load(f"runs/9bb744c71df8eb74/data/forks/fork-{i}.npz")["clock"] for i in range(32,64)]).astype(float)
g=np.random.default_rng(1)
for a,t in((0,0),(1,1024),(2,2048),(4,6144)):
    y=T[:,a].mean(-1).ravel(); X=[]
    for i in range(32,64):
        S=np.load(f"{SHARDS}/train-{i}.npz")["states"][0,:,:,0] if t else None
        for r in range(2): X.append(features(S[r,t//512-1] if t else initial(5620000+i+200*r)[0]))
    X=np.array(X); rho=np.array([spearmanr(x,y)[0] for x in X.T])
    rx=np.apply_along_axis(rankdata,0,X); rx=(rx-rx.mean(0))/rx.std(0); ry=rankdata(y); ry=(ry-ry.mean())/ry.std()
    null=[abs(rx.T@g.permutation(ry)/64).max() for _ in range(4000)]
    print("step",t,"best-of-12 chance level (95%%) %.2f"%np.percentile(null,95)," ".join(f"{n}={v:+.2f}" for n,v in zip(NAMES,rho)))
