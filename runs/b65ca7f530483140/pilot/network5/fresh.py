from lab import *
np.set_printoptions(precision=3,suppress=True,linewidth=200)
if __name__=="__main__":
    n,N,pr=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); S,D,L,c=load()
    g=np.random.default_rng([990,n]); d=g.standard_normal((N,432))*0.04*np.linalg.norm(S[n,0])/432**.5; d[0]=0
    A=np.repeat(S[n][None],N,0); A[:,0]+=d.astype("f"); a,k=run(A,4096,16384,100+n,every=512,rows=8192,procs=pr); y=a[:,15:24].mean(1); cut,e=split(y); hi=y>cut; b=direction(D,L,n); p=d@b
    r=np.argsort(np.argsort(p)); m=hi.sum(); auc=(r[hi].sum()-m*(m-1)/2)/(m*(N-m)); np.savez(H+f"fresh{n}.npz",a=a,d=d,W=k[:,:,0],p=p)
    print(f"net {n}: mean {y.mean():.3f} sd {y.std():.4f} two-group share {e:.2f} (Gaussian .64) hi {hi.mean():.2f} gap {y[hi].mean()-y[~hi].mean():.3f} | frozen direction r {np.corrcoef(p,y)[0,1]:.2f} AUC {auc:.2f} | hist {np.histogram(y,14)[0]}",flush=True)
