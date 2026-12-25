from lab import *
np.set_printoptions(precision=3,suppress=True,linewidth=210)
z=np.load(H+"fresh5.npz"); a=z["a"]; y=a[:,15:24].mean(1); cut,_=split(y); hi=y>cut; st=4096+512*(np.arange(24)+1)
print(st); print("lo ",a[~hi].mean(0)); print("hi ",a[hi].mean(0)); print("d' ",((a[hi].mean(0)-a[~hi].mean(0))/np.sqrt((a[hi].var(0)+a[~hi].var(0))/2)).round(1))
y2=a[:,12:16].mean(1); print("window 10,752..12,288: two-group",split(y2), "same groups:",((y2>split(y2)[0])==hi).mean(), np.histogram(y2,14)[0])
W=z["W"].astype(float) # n,24,432
names=[f"in{i}" for i in range(16)]+[f"R{i}<{j}" for i in range(16) for j in range(16)]+[f"out{o}<{j}" for o in range(10) for j in range(16)]
for k in (0,1,2,3,4,5,6,7,8,9,10,12,15):
    A,B=W[hi,k],W[~hi,k]; d=(A.mean(0)-B.mean(0))/np.sqrt((A.var(0)+B.var(0))/2+1e-12); o=np.argsort(-abs(d))[:7]; dm=np.linalg.norm(A.mean(0)-B.mean(0)); print(st[k],"|mean gap|",round(dm,2),"  ".join(f"{names[i]} {A.mean(0)[i]:+.2f}/{B.mean(0)[i]:+.2f}(d {d[i]:+.1f})" for i in o))
