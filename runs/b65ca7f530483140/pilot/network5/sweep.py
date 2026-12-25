from lab import *
np.set_printoptions(precision=3,suppress=True,linewidth=210)
if __name__=="__main__":
    S,D,L,c=load(); b=direction(D,L,5); u=b/np.linalg.norm(b); size=0.04*np.linalg.norm(S[5,0])
    lam=np.linspace(-1.0,1.0,40); A=np.repeat(S[5][None],40,0); A[:,0]=(S[5,0].astype(float)+lam[:,None]*size*u).astype("f")
    a,k=run(A,4096,8192,int(sys.argv[1]),every=1024,rows=2048); print(f"stream {sys.argv[1]}: position along frozen direction (units: one shake length), unit 1 input weight at 5120/6144/7168/8192"); W=k[:,:,0,1]
    for l,r in zip(lam,W): print(f"{l:+.3f} {r}")
