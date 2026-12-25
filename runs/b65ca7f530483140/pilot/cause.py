from lab import *
np.set_printoptions(precision=3,suppress=True,linewidth=210)
def idx(i,part="unit"):
    m=np.zeros(432,bool); R=np.zeros((16,16),bool); O=np.zeros((10,16),bool); m[i]=True; R[i]=True
    if part=="unit": R[:,i]=True; O[:,i]=True
    m[16:272],m[272:]=R.ravel(),O.ravel(); return m
if __name__=="__main__":
    fork,END,H_=int(sys.argv[1]),12288,14; S,_,_,_=load(); z=np.load(H+"fresh5.npz"); d,a=z["d"],z["a"]; y=a[:,15:24].mean(1); cut,_=split(y); hi=y>cut
    g=np.random.default_rng([5,fork]); lo_i=g.permutation(np.where(~hi)[0]); hi_i=g.permutation(np.where(hi)[0])[:len(lo_i)]; use=np.r_[lo_i,hi_i]
    A=np.repeat(S[5][None],len(use),0); A[:,0]+=d[use].astype("f"); _,k=run(A,4096,fork,105,every=fork-4096,rows=1024); F=k[:,-1]; Lo,Hi=F[:len(lo_i)],F[len(lo_i):]
    arms,tag=[],[]
    for h in range(H_):
        for side,own,opp in (("lo",Lo,Hi),("hi",Hi,Lo)):
            base=own[h]; o=opp[h]; same=own[H_+h%(len(own)-H_)]; r=int(g.choice([i for i in range(16) if i!=1]))
            for name,donor,m in (("intact",base,None),("unit 1, opposite",o,idx(1)),("unit 1 incoming only, opposite",o,idx(1,"row")),("all but unit 1, opposite",o,~idx(1)),("random other unit, opposite",o,idx(r)),("SHAM unit 1, same side",same,idx(1))):
                u=base.copy()
                if m is not None: u[:,m]=donor[:,m]
                arms.append(u); tag.append((side,name))
    # continue on the same future: advance the generator past the shared prefix by using its own seed
    acc,k=run(np.array(arms),fork,END,905,rows=8192); s=acc[:,-4:].mean(1); w=k[:,(8192-fork)//512-1,0,1]; T=np.array(tag)
    print(f"swap at {fork}, new future; mean accuracy 10,752..12,288 and unit 1 input weight at 8,192")
    f=lambda sd,n:(s[(T[:,0]==sd)&(T[:,1]==n)],w[(T[:,0]==sd)&(T[:,1]==n)]); gap=f("hi","intact")[0]-f("lo","intact")[0]
    for n in dict.fromkeys(T[:,1]):
        (a1,w1),(a2,w2)=f("lo",n),f("hi",n); moved=((a1-f("lo","intact")[0])+(f("hi","intact")[0]-a2))/2; b=[(lambda q:moved[q].mean()/gap[q].mean())(g.integers(0,H_,H_)) for _ in range(4000)]
        print(f"  {n:32s} worse host {a1.mean():.3f} (in1 {w1.mean():.2f}, >1.3 in {(w1>1.3).mean():.2f})   better host {a2.mean():.3f} (in1 {w2.mean():.2f}, >1.3 in {(w2>1.3).mean():.2f})   share of gap moved {moved.mean()/gap.mean():+.2f} [{np.percentile(b,2.5):+.2f},{np.percentile(b,97.5):+.2f}]")
