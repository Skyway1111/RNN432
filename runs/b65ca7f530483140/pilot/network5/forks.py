from lab import *
np.set_printoptions(precision=2,suppress=True,linewidth=210)
if __name__=="__main__":
    out=[]
    for n in map(int,sys.argv[1:]):
        S,_,_,_=load(); N=24; d=np.random.default_rng([990,n]).standard_normal((N,432))*0.04*np.linalg.norm(S[n,0])/432**.5; A=np.repeat(S[n][None],N,0); A[:,0]+=d.astype("f"); a,k=run(A,4096,10240,100+n,every=1024,rows=8192,procs=1); np.savez(H+f"forks{n}.npz",a=a,W=k[:,:,0]); print("done",n,flush=True)
