"""On fresh iid pairs, measure whether specifically targeted examples improve."""
from common import *

AGES=[FORK,10752,14336,15360,19456,23552,24576]
def transfer(path=root/'transfer.npz'):
    test=[gen(k,NTEST//1024) for k in (5603000,5603001)]
    def q(w):
        return np.stack([score(w,p)[0] for p in test])
    ref=sum(q(w) for w in np.load(cache/'refw.npy'))/16
    out=[]
    for i in range(N):
        if i%2==0:
            def calc(j):
                u,v=np.load(cache/f'vf{j}.npy')
                r=(q(u)+q(v))/2-ref
                return np.where(r[0]>=r[1],1,-1)
            a,b=calc(i),calc(i+1)
        sign=a if i%2==0 else b
        disagree=a!=b
        obj=np.load(cache/f'main{i}.npz')
        ws=obj['w']
        def measure(w):
            p=q(w)
            delta=(p[0]-p[1])*sign
            return [p.mean(dtype='d'),delta.mean(),delta[disagree].mean()]
        out.append([[measure(w[t//512-1]) for w in ws] for t in AGES])
    np.savez_compressed(path,ages=AGES,q=np.array(out))
    print('Transfer',digest(np.array(out)),np.shape(out),'CPU',cpu())
if __name__=='__main__': transfer()
