import numpy as np
from scipy.stats import spearmanr
F=[np.load(f"runs/9bb744c71df8eb74/data/forks/fork-{i}.npz") for i in range(32,64)]
T=np.stack([z["clock"] for z in F]).astype(float); ages=F[0]["ages"]; g=np.random.default_rng(0)
A=np.stack([z["acc"] for z in F])
for a,t in enumerate(ages):
    x,y=T[:,a,:,0].ravel(),T[:,a,:,1].ravel(); ok=(x<24064)&(y<24064)
    null=[np.corrcoef(x,g.permutation(y))[0,1] for _ in range(4000)]
    # partner start on the same data: is the stream, not the state, what agrees?
    p=T[:,a,::-1,1].ravel(); same=T[:,a,::-1,0].ravel()
    print(t,"spearman %.3f"%spearmanr(x,y)[0],"finished only n=%d r=%.3f"%(ok.sum(),np.corrcoef(x[ok],y[ok])[0,1]),"shuffled 97.5%% %.3f"%np.percentile(null,97.5),
      "other start: diff data %.3f same data %.3f"%(np.corrcoef(x,p)[0,1],np.corrcoef(x,same)[0,1]), "curves differ rms %.4f"%np.sqrt(np.nanmean((A[:,a,:,0]-A[:,a,:,1])**2)))
print("archived finish vs fork finish from step 0, r",end=" ")
p=np.load("results/experiments/lessons/panel.npz")["acc"][:,0,0].mean(-2); ok=p>=.75; r=ok[...,:-2]&ok[...,1:-1]&ok[...,2:]; old=np.where(r.any(-1),(r.argmax(-1)+1)*512,24064)
print(round(np.corrcoef(old.ravel(),T[:,0].mean(-1).ravel())[0,1],3), "finish quantiles",np.percentile(old,[10,50,90]))
