"""Out-of-pool forecast of the pressure contrast. No observed training states."""
from common import *

def predict(path=root/'dose.npz'):
    panels=[gen(k,32) for k in (5608000,5608001)]
    def delta(w):
        a,b=[score(w,x)[0] for x in panels]
        return a-b
    ref=sum(delta(w) for w in np.load(cache/'refw.npy'))/16
    out=[]
    for i in range(0,N,2):
        u,v=[sum(delta(w) for w in np.load(cache/f'vf{k}.npy'))*.5 for k in (i,i+1)]
        a,b=[np.where(q>=ref,1,-1) for q in (u,v)]
        out.extend([[(u*(a-b)).mean(),(a!=b).mean()],[(v*(b-a)).mean(),(a!=b).mean()]])
    np.savez_compressed(path,dose=np.array(out))
    print('dose',digest(np.array(out)),len(out),'CPU',cpu())
if __name__=='__main__': predict()
