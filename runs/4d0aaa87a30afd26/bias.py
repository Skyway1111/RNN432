"""Post hoc accounting for the same frozen 4.32M single-layout losses."""
import resource
import time

import numpy as np

from report import mean, mix, show
from trial import BOOT, BUDGETS, COPIES, HERE, N, NAMES, REPS, SIGMAS, digest


def split(label, w, data):
    cost, error, var, truth_var = data
    cost, signed, layout, risk = [mean(w,x) for x in
            (cost, error, var*REPS/(REPS-1), var+error**2-truth_var[:,None,None])]
    def amount(v):
        return mix(cost,v,BUDGETS[1])[0]
    free = mix(np.broadcast_to(cost[:,:1],cost.shape),risk,BUDGETS[1])[0]
    b,l,r = map(amount,(signed,layout,risk))
    def diff(v):
        return 1e6*(v[:,1]-v[:,0])
    print("Bias",label,show(1e3*b[:,0],1e3*b[:,1],diff(b**2),diff(r-l-b**2),diff(l),diff(r),
                            free[:,1]/r[:,0],r[:,1]/free[:,1]))


def main():
    print("Exploratory 4.32M matched risk decomposition. Base bias S W x1000. W minus S x1e6 in "
          "squared signed group bias, residual (direction, level mixture, finite-sample error), conditional "
          "layout variance, total. W at S levels / S if extra checks were free, W / W at S levels. "
          "Layout variance uses ddof=1 across 16 randomizations. Bias squared is plug-in and pooled signs can cancel.")
    bs = np.random.default_rng(BOOT).multinomial(COPIES,np.full(COPIES,1/COPIES),size=(10000,len(NAMES)))
    weight = np.concatenate([np.ones_like(bs[:1]),bs]).astype(float)
    files = []
    for name in NAMES:
        with np.load(HERE/(name+".npz")) as z:
            assert z["digest"] == digest()
            p = z["hits"].sum(1)/N
            files.append((z["cost"][:,:2],z["avg"][:,:2]-p[:,None,None],z["var"][:,:2],p*(1-p)/(N-1)))
    for s,sigma in enumerate(SIGMAS):
        print("Bias sigma",sigma)
        for b,label in enumerate((*NAMES,"all")):
            sl = slice(None) if label == "all" else slice(b,b+1)
            w = weight[:,sl].reshape(len(weight),-1)
            data = [np.concatenate(cols)[s::2] for cols in zip(*files[sl])]
            split(label,w/w.shape[1],data)
    print("Bias report CPU_s peak_KiB",time.process_time(),resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    main()
