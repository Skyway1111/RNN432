from lab import *
np.set_printoptions(precision=3,suppress=True,linewidth=210)
if __name__=="__main__":
    S,D,L,c=load(); b=direction(D,L,5); u=b/np.linalg.norm(b)*0.04*np.linalg.norm(S[5,0]); lo,hi=-.077,-.026; w0=S[5,0].astype(float)
    for r in range(4):
        lam=np.linspace(lo,hi,14)[1:-1]; A=np.repeat(S[5][None],12,0); A[:,0]=(w0+lam[:,None]*u).astype("f"); a,k=run(A,4096,8192,105,every=4096,rows=1024,procs=2); w=np.r_[9,k[:,-1,0,1],0]; g=np.r_[lo,lam,hi]; i=np.where((w[:-1]>1.4)&(w[1:]<=1.4))[0][0]; lo,hi=g[i],g[i+1]; print(f"round {r}: in1 at 8192 {w[1:-1]} -> boundary in [{lo:.7f},{hi:.7f}]",flush=True)
    A=np.repeat(S[5][None],2,0); A[:,0]=(w0+np.array([lo,hi])[:,None]*u).astype("f"); _,k=run(A,4096,8704,105,every=256,rows=1024,procs=2); d=(k[0,:,0]-k[1,:,0]).astype(float); e=d**2; R=e[:,16:272].reshape(-1,16,16); O=e[:,272:].reshape(-1,10,16)
    per=np.stack([e[:,i]+R[:,i].sum(1)+O[:,:,i].sum(1) for i in range(16)],1); per/=per.sum(1,keepdims=True); own=e[:,1]+R[:,1].sum(1)+R[:,:,1].sum(1)-R[:,1,1]+O[:,:,1].sum(1)
    print("start |diff|/|w|",np.linalg.norm(A[0,0].astype(float)-A[1,0])/np.linalg.norm(w0)); print("step, distance, share touching unit 1 (chance .10), top receiving units, in1 of each")
    for j in range(k.shape[1]): o=np.argsort(-per[j])[:3]; print(4096+256*(j+1),f"{e[j].sum()**.5:.2e}",f"{own[j]/e[j].sum():.2f}",[(int(q),round(per[j,q],2)) for q in o],k[:,j,0,1])
